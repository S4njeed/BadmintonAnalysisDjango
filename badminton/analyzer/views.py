"""
Views for the Analyzer app - handles HTTP requests and renders responses.
"""

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login  # Import login function
from django.contrib.auth.decorators import login_required  # Import login_required
from django.core.cache import cache
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse

from .forms import VideoUploadForm, SignUpForm  # Import SignUpForm
from .models import VideoAnalysis, compute_file_sha256, safe_delete_unreferenced_file
from .services.ollama_feedback_service import parse_coaching_feedback
from .services.video_analysis_app import DjangoVideoAnalysisApp

logger = logging.getLogger(__name__)

# Bounded worker pool to prevent GPU/VRAM exhaustion under concurrent requests
ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get('ANALYSIS_MAX_WORKERS', '1'))))

# Global dictionary to track running analysis tasks
running_analyses = {}
_running_lock = threading.Lock()


def _is_rate_limited(key: str, limit: int, window_sec: int) -> bool:
    """Simple cache-backed fixed-window rate limiter."""
    count = cache.get(key, 0)
    if count >= limit:
        return True
    cache.set(key, count + 1, timeout=window_sec)
    return False


def _prune_running_analyses(max_age_sec: int = 3600) -> None:
    now = time.time()
    with _running_lock:
        stale = [
            k for k, v in running_analyses.items()
            if v.get('status') in ('completed', 'error') and (now - float(v.get('updated_at', now))) > max_age_sec
        ]
        for k in stale:
            running_analyses.pop(k, None)


def _get_owned_analysis(request, analysis_id: int) -> VideoAnalysis:
    """Enforce object-level ownership (IDOR protection); staff may access any record."""
    if request.user.is_staff:
        return get_object_or_404(VideoAnalysis, id=analysis_id)
    return get_object_or_404(VideoAnalysis, id=analysis_id, user=request.user)


def home(request):
    """Home page view."""
    form = VideoUploadForm()
    if request.user.is_authenticated:
        recent_qs = VideoAnalysis.objects.filter(user=request.user, is_analyzed=True).order_by('-created_at')[:3]
    else:
        recent_qs = VideoAnalysis.objects.none()
    context = {
        'form': form,
        'recent_analyses': recent_qs,
    }
    return render(request, 'analyzer/index.html', context)

@login_required # Require login for upload
def upload_video(request):
    """Handle video upload and initial analysis configuration with SHA-256 deduplication."""
    if request.method == 'POST':
        form = VideoUploadForm(request.POST, request.FILES)
        if form.is_valid():
            uploaded_file = request.FILES['input_video']
            sha = compute_file_sha256(uploaded_file)

            analysis = form.save(commit=False)
            analysis.user = request.user # Associate the logged-in user
            analysis.video_sha256 = sha

            # Reuse existing canonical file on disk if an identical video was already uploaded
            reused_name = None
            existing_qs = VideoAnalysis.objects.filter(video_sha256=sha).exclude(input_video='')
            for existing in existing_qs:
                if existing.input_video and existing.input_video.name:
                    try:
                        if existing.input_video.storage.exists(existing.input_video.name):
                            reused_name = existing.input_video.name
                            break
                    except Exception:
                        continue

            if reused_name:
                analysis.input_video = reused_name
            analysis.save() # Now save the instance
            return redirect('analyzer:analysis_detail', analysis_id=analysis.id)
    else:
        form = VideoUploadForm()
    
    return render(request, 'analyzer/upload.html', {'form': form})


@login_required
def analysis_detail(request, analysis_id):
    """Display detailed view of an analysis owned by the current user."""
    analysis = _get_owned_analysis(request, analysis_id)

    # Convert to string for consistent lookup
    str_analysis_id = str(analysis_id)

    summary = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
    timing = summary.get('timing') if isinstance(summary.get('timing'), dict) else {}
    prep_t = timing.get('preparation_time')
    follow_t = timing.get('follow_through_time')
    total_shot_duration = None
    if isinstance(prep_t, (int, float)) and isinstance(follow_t, (int, float)):
        total_shot_duration = float(prep_t) + float(follow_t)

    fw_phases = ((summary.get('footwork_3d') or {}).get('phases')) or {}
    hit_footwork = fw_phases.get('hit') or fw_phases.get('pre_hit')
    parsed_feedback = parse_coaching_feedback(summary.get('ai_feedback', ''))
    overlay_telemetry = summary.get('overlay_telemetry') if isinstance(summary.get('overlay_telemetry'), dict) else None

    with _running_lock:
        run_entry = running_analyses.get(str_analysis_id)
    is_actually_running = bool(
        run_entry and run_entry.get('status') in ('starting', 'running') and not analysis.is_analyzed
    )

    context = {
        'analysis': analysis,
        'is_running': is_actually_running,
        'MEDIA_URL': settings.MEDIA_URL,  # Add MEDIA_URL for HLS streaming paths
        'parsed_feedback': parsed_feedback,
        'total_shot_duration': total_shot_duration,
        'hit_footwork': hit_footwork,
        'overlay_telemetry': overlay_telemetry,
    }
    return render(request, 'analyzer/analysis_detail.html', context)

@login_required # Require login to view history
def analysis_history(request):
    """Display user's analysis history."""
    # Filter analyses by the currently logged-in user
    analyses = VideoAnalysis.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'analyzer/history.html', {'analyses': analyses})


@login_required
def start_analysis(request, analysis_id):
    """Start the analysis process for a video owned by the current user."""
    import json
    from .services.court_calibration_service import compute_homography

    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    if _is_rate_limited(f'rl:start:{request.user.id}', limit=10, window_sec=60):
        return JsonResponse({'status': 'error', 'message': 'Too many requests. Please wait a minute.'}, status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    _prune_running_analyses()
    
    # Don't restart if actively starting or running; clean up finished/errored entries
    str_analysis_id = str(analysis_id)
    with _running_lock:
        existing_run = running_analyses.get(str_analysis_id) or running_analyses.get(analysis_id)
        if existing_run:
            if existing_run.get('status') in ('starting', 'running'):
                return JsonResponse({
                    'status': 'running',
                    'message': 'Analysis already running'
                })
            running_analyses.pop(str_analysis_id, None)
            running_analyses.pop(analysis_id, None)

    # Parse optional pre-analysis 3D court world settings from JSON POST body
    payload = {}
    if request.body:
        try:
            payload = json.loads(request.body.decode('utf-8')) or {}
        except Exception:
            payload = {}

    update_fields = []
    if 'enable_3d_court_world' in payload:
        analysis.enable_3d_court_world = bool(payload['enable_3d_court_world'])
        update_fields.append('enable_3d_court_world')
    if payload.get('court_region') in dict(VideoAnalysis.COURT_REGIONS):
        analysis.court_region = payload['court_region']
        update_fields.append('court_region')
    if payload.get('dominant_hand') in dict(VideoAnalysis.DOMINANT_HAND_CHOICES):
        analysis.dominant_hand = payload['dominant_hand']
        update_fields.append('dominant_hand')

    # Clear previous results if any (and collect old paths to delete if unreferenced)
    old_files_to_cleanup = []
    if analysis.is_analyzed:
        for field_name in ('output_video', 'pre_hit_frame', 'hit_frame', 'follow_through_frame'):
            field_file = getattr(analysis, field_name, None)
            if field_file and getattr(field_file, 'name', None):
                old_files_to_cleanup.append((field_file.storage, field_file.name))
        analysis.is_analyzed = False
        analysis.output_video = None
        analysis.pre_hit_frame = None
        analysis.hit_frame = None
        analysis.follow_through_frame = None
        analysis.analysis_summary = None
        update_fields.extend([
            'is_analyzed', 'output_video', 'pre_hit_frame',
            'hit_frame', 'follow_through_frame', 'analysis_summary',
        ])

    if payload.get('points') and len(payload['points']) == 4:
        homography = compute_homography(payload['points'], court_region=analysis.court_region)
        if homography is not None:
            summary_seed = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
            summary_seed['court_calibration'] = {
                'points': payload['points'],
                'court_region': analysis.court_region,
                'homography': homography,
            }
            analysis.analysis_summary = summary_seed
            if 'analysis_summary' not in update_fields:
                update_fields.append('analysis_summary')

    if update_fields:
        analysis.save(update_fields=list(dict.fromkeys(update_fields)))
        for storage, old_name in old_files_to_cleanup:
            safe_delete_unreferenced_file(storage, old_name, exclude_pk=analysis.pk)
    
    # Create the analyzer instance
    analyzer = DjangoVideoAnalysisApp(analysis)
    
    # Store in running analyses - ensure the key is a string
    str_analysis_id = str(analysis_id)
    with _running_lock:
        running_analyses[str_analysis_id] = {
            'analyzer': analyzer,
            'progress': 0,
            'status': 'starting',
            'message': 'Initializing analysis...',
            'updated_at': time.time(),
        }
    
    # Submit to bounded worker pool instead of spawning unbounded threads
    ANALYSIS_EXECUTOR.submit(run_analysis_thread, analysis_id, analyzer)
    
    return JsonResponse({
        'status': 'started',
        'message': 'Analysis started successfully'
    })


def run_analysis_thread(analysis_id, analyzer):
    """Run the analysis in a bounded background worker."""
    str_analysis_id = str(analysis_id)
    
    try:
        logger.info("Starting analysis worker for ID: %s", str_analysis_id)
        with _running_lock:
            if str_analysis_id in running_analyses:
                running_analyses[str_analysis_id]['status'] = 'running'
                running_analyses[str_analysis_id]['updated_at'] = time.time()
        
        result = analyzer.analyze_video()
        
        if result.get('status') == 'complete':
            with _running_lock:
                if str_analysis_id in running_analyses:
                    running_analyses[str_analysis_id]['status'] = 'completed'
                    running_analyses[str_analysis_id]['message'] = 'Analysis completed successfully'
                    running_analyses[str_analysis_id]['updated_at'] = time.time()
            time.sleep(10)
            with _running_lock:
                running_analyses.pop(str_analysis_id, None)
        else:
            with _running_lock:
                if str_analysis_id in running_analyses:
                    running_analyses[str_analysis_id]['status'] = 'error'
                    running_analyses[str_analysis_id]['message'] = result.get('message', 'Analysis failed')
                    running_analyses[str_analysis_id]['updated_at'] = time.time()
            
    except Exception:
        logger.exception("Unhandled error in analysis worker for ID %s", str_analysis_id)
        with _running_lock:
            if str_analysis_id in running_analyses:
                running_analyses[str_analysis_id]['status'] = 'error'
                running_analyses[str_analysis_id]['message'] = 'Analysis failed due to an internal error.'
                running_analyses[str_analysis_id]['updated_at'] = time.time()


@login_required
def analysis_progress(request, analysis_id):
    """Get the current progress of an analysis owned by the current user."""
    try:
        analysis = _get_owned_analysis(request, analysis_id)
        analysis_id_str = str(analysis_id)
        
        with _running_lock:
            analyzer_data = running_analyses.get(analysis_id_str)
        if analyzer_data:
            if 'analyzer' in analyzer_data:
                analyzer = analyzer_data['analyzer']
                return JsonResponse({
                    'status': analyzer_data['status'],
                    'progress': analyzer.progress,
                    'message': analyzer.status_message
                })
            return JsonResponse({
                'status': 'error',
                'progress': 0,
                'message': 'Analysis configuration error'
            })
        
        if analysis.is_analyzed:
            return JsonResponse({
                'status': 'completed',
                'progress': 100,
                'message': 'Analysis completed',
                'result_url': reverse('analyzer:analysis_detail', args=[analysis_id])
            })
        return JsonResponse({
            'status': 'not_started',
            'progress': 0,
            'message': 'Analysis has not been started'
        })
    except Http404:
        raise
    except Exception:
        logger.exception("Error checking progress for analysis %s", analysis_id)
        return JsonResponse({
            'status': 'error',
            'progress': 0,
            'message': 'Error checking analysis progress.'
        }, status=500)


@login_required
def stop_analysis(request, analysis_id):
    """Stop a running analysis owned by the current user."""
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    _get_owned_analysis(request, analysis_id)
    str_analysis_id = str(analysis_id)
    with _running_lock:
        entry = running_analyses.get(str_analysis_id)
    if not entry:
        return JsonResponse({
            'status': 'error',
            'message': 'No analysis running with this ID'
        })
    
    analyzer = entry['analyzer']
    response = analyzer.request_stop()
    
    return JsonResponse({
        'status': 'stopping',
        'message': response
    })


@login_required
def download_analysis(request, analysis_id):
    """Stream the analyzed video to its owner without loading the entire file into RAM."""
    analysis = _get_owned_analysis(request, analysis_id)
    
    if not analysis.output_video:
        raise Http404("No analyzed video available")
    
    file_path = analysis.output_video.path
    if not os.path.isfile(file_path):
        raise Http404("No analyzed video available")
    file_name = os.path.basename(file_path)
    
    content_type = 'video/mp4'
    if file_name.endswith('.avi'):
        content_type = 'video/x-msvideo'
    elif file_name.endswith('.mov'):
        content_type = 'video/quicktime'
    elif file_name.endswith('.webm'):
        content_type = 'video/webm'
    
    resp = FileResponse(open(file_path, 'rb'), as_attachment=True, filename=file_name, content_type=content_type)
    resp['X-Content-Type-Options'] = 'nosniff'
    return resp


@login_required
def delete_analysis(request, analysis_id):
    """Delete a specific analysis entry belonging to the user."""
    if request.method != 'POST':
        messages.error(request, "Invalid request method.")
        return redirect('analyzer:analysis_history')

    analysis = _get_owned_analysis(request, analysis_id)

    try:
        analysis_title = analysis.title or f"Analysis {analysis.id}"
        analysis.delete()
        messages.success(request, f'Successfully deleted "{analysis_title}".')
    except Exception:
        logger.exception("Error deleting analysis %s", analysis_id)
        messages.error(request, "Could not delete analysis due to an internal error.")

    return redirect('analyzer:analysis_history')

def signup(request):
    """Handle user registration with per-IP POST throttling."""
    if request.method == 'POST':
        ip = request.META.get('REMOTE_ADDR', 'unknown')
        if _is_rate_limited(f'rl:signup:{ip}', limit=10, window_sec=300):
            return HttpResponse('Too many signup attempts. Please try again later.', status=429)
        form = SignUpForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registration successful. You are now logged in.")
            return redirect('analyzer:home')
        else:
            messages.error(request, "Please correct the errors below.")
    else:
        form = SignUpForm()
    return render(request, 'registration/signup.html', {'form': form})


@login_required
def detect_court(request, analysis_id):
    """Inspect initial video frames to detect white court lines / top-angle view and propose 4 corners."""
    import cv2
    from .services.court_calibration_service import (
        detect_white_line_court,
        extract_static_floor_frame,
    )

    if _is_rate_limited(f'rl:court:{request.user.id}', limit=15, window_sec=60):
        return JsonResponse({'status': 'error', 'message': 'Too many requests. Please wait a minute.'}, status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    if not analysis.input_video:
        return JsonResponse({'status': 'error', 'message': 'No input video'}, status=400)

    cap = cv2.VideoCapture(analysis.input_video.path)
    frames = []
    for _ in range(45):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        return JsonResponse({'status': 'error', 'message': 'Could not read video frame'}, status=500)

    floor_frame = extract_static_floor_frame(frames)
    if floor_frame is None:
        floor_frame = frames[0]
    h, w = floor_frame.shape[:2]
    result = detect_white_line_court(floor_frame)
    result['frame_width'] = w
    result['frame_height'] = h
    result['status'] = 'ok'
    return JsonResponse(result)


@login_required
def analysis_first_frame(request, analysis_id):
    """Serve clean static floor composite JPEG from initial frames for court calibration."""
    import cv2
    from .services.court_calibration_service import extract_static_floor_frame

    if _is_rate_limited(f'rl:firstframe:{request.user.id}', limit=15, window_sec=60):
        return HttpResponse('Too many requests. Please wait a minute.', status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    if not analysis.input_video:
        raise Http404("No input video")

    cap = cv2.VideoCapture(analysis.input_video.path)
    frames = []
    for _ in range(30):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise Http404("Could not read video frame")

    floor_frame = extract_static_floor_frame(frames)
    if floor_frame is None:
        floor_frame = frames[0]
    ok, buf = cv2.imencode('.jpg', floor_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise Http404("Could not encode frame")
    resp = HttpResponse(buf.tobytes(), content_type='image/jpeg')
    resp['X-Content-Type-Options'] = 'nosniff'
    return resp


@login_required
def save_court_calibration(request, analysis_id):
    """Save 4-point (full or partial net-anchored) calibration and compute extrapolated 3D court world."""
    import cv2
    import json
    from .services.court_calibration_service import (
        CALIBRATION_PRESETS,
        compute_homography_from_landmarks,
    )
    from .services.court_world_3d_service import CourtWorld3D

    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    analysis = _get_owned_analysis(request, analysis_id)
    try:
        payload = json.loads(request.body.decode('utf-8'))
        raw_points = payload.get('points', [])
        if (
            not isinstance(raw_points, list)
            or len(raw_points) != 4
            or not all(
                isinstance(p, list)
                and len(p) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in p)
                for p in raw_points
            )
        ):
            return JsonResponse({'status': 'error', 'message': '4 finite numeric [x, y] points required'}, status=400)
        points = [[float(p[0]), float(p[1])] for p in raw_points]
        court_region = payload.get('court_region', 'full')
        landmark_keys = payload.get('landmark_keys') or CALIBRATION_PRESETS.get(court_region)
    except Exception:
        return JsonResponse({'status': 'error', 'message': 'Invalid JSON payload'}, status=400)

    homography = compute_homography_from_landmarks(
        points, landmark_keys=landmark_keys, court_region=court_region
    )
    if homography is None:
        return JsonResponse({'status': 'error', 'message': '4 distinct, non-collinear landmark points required'}, status=400)

    # Determine video dimensions to build full CourtWorld3D & extrapolate court lines
    h_img, w_img = 1080, 1920
    if analysis.input_video:
        cap = cv2.VideoCapture(analysis.input_video.path)
        ret, fr = cap.read()
        cap.release()
        if ret and fr is not None:
            h_img, w_img = fr.shape[:2]

    extrapolated_lines = []
    court_world_data = None
    try:
        world = CourtWorld3D(
            points, (h_img, w_img), court_region=court_region, landmark_keys=landmark_keys
        )
        extrapolated_lines = world.get_extrapolated_court_lines_px()

        data = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
        phase_positions = {}
        samples = []
        key_frames = data.get('key_frames') if isinstance(data.get('key_frames'), dict) else {}
        for phase in ('pre_hit', 'hit', 'follow_through'):
            kdata = key_frames.get(phase)
            if not isinstance(kdata, dict):
                continue
            kps = kdata.get('keypoints')
            if isinstance(kps, list) and len(kps) > 16:
                l_ank, r_ank = kps[15], kps[16]
                fx = 0.5 * (float(l_ank[0]) + float(r_ank[0]))
                fy = 0.5 * (float(l_ank[1]) + float(r_ank[1]))
                pos = world.project_hmr_to_world([fx, fy])
                pos['timestamp'] = kdata.get('timestamp', 0.0)
                phase_positions[phase] = {'x_m': pos['x_m'], 'y_m': pos['y_m'], 'zone': pos['zone']}
                samples.append(pos)

        court_world_data = world.summarize_court_movement(samples, phase_positions=phase_positions)
    except Exception:
        court_world_data = None

    data = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
    data['court_calibration'] = {
        'points': points,
        'court_region': court_region,
        'landmark_keys': landmark_keys,
        'homography': homography,
    }
    if court_world_data is not None:
        data['court_world_3d'] = court_world_data
    analysis.analysis_summary = data
    analysis.court_region = court_region if court_region in dict(VideoAnalysis.COURT_REGIONS) else analysis.court_region
    analysis.save(update_fields=['analysis_summary', 'court_region'])
    return JsonResponse({
        'status': 'ok',
        'homography': homography,
        'court_region': court_region,
        'landmark_keys': landmark_keys,
        'extrapolated_lines': extrapolated_lines,
        'court_world_3d': court_world_data,
        'frame_width': w_img,
        'frame_height': h_img,
    })
