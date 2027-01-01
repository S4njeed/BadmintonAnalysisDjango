"""
Views for the Analyzer app - handles HTTP requests and renders responses.
"""

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login  # Import login function
from django.contrib.auth.decorators import login_required  # Import login_required
from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.paginator import Paginator
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse

from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme

from .forms import VideoUploadForm, SignUpForm  # Import SignUpForm
from .models import AnalysisJob, SiteSecuritySettings, VideoAnalysis, compute_file_sha256, safe_delete_unreferenced_file
from .services.ollama_feedback_service import (
    build_rally_tactical_summary,
    generate_feedback,
    parse_coaching_feedback,
)
from .services.shot_catalog import get_stroke_family_css_class
from .services.shuttle_trajectory_service import STROKE_TYPE_LABELS
from .services.video_analysis_app import DjangoVideoAnalysisApp

logger = logging.getLogger(__name__)

# Bounded worker pools to prevent GPU/VRAM exhaustion under concurrent requests
ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get('ANALYSIS_MAX_WORKERS', '1'))))
FEEDBACK_EXECUTOR = ThreadPoolExecutor(max_workers=1)

_VALID_SHOT_TYPES = frozenset(k for k, _ in VideoAnalysis.SHOT_TYPES)
_VALID_COURT_REGIONS = frozenset(k for k, _ in VideoAnalysis.COURT_REGIONS)
_VALID_DOMINANT_HANDS = frozenset(k for k, _ in VideoAnalysis.DOMINANT_HAND_CHOICES)

# In-memory live handles paired with DB-persisted AnalysisJob records
running_analyses = {}
_running_lock = threading.Lock()
_active_feedback_ids = set()
_ORPHAN_JOB_TIMEOUT_SEC = 1800
_ORPHAN_FEEDBACK_TIMEOUT_SEC = 90


def _normalize_shot_filter(raw_value: str) -> str:
    selected = (raw_value or 'all').strip().lower()
    return selected if selected == 'all' or selected in _VALID_SHOT_TYPES else 'all'


def _submit_feedback_job(analysis_id: int, keyframe_paths: dict) -> None:
    aid = int(analysis_id)
    with _running_lock:
        _active_feedback_ids.add(aid)
    try:
        FEEDBACK_EXECUTOR.submit(_run_deferred_feedback, analysis_id, keyframe_paths)
    except Exception:
        with _running_lock:
            _active_feedback_ids.discard(aid)
        raise


def _extract_video_floor_frame(video_path: str, max_frames: int):
    import cv2
    from .services.court_calibration_service import extract_static_floor_frame

    cap = cv2.VideoCapture(video_path)
    frames = []
    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        return None
    floor_frame = extract_static_floor_frame(frames)
    return floor_frame if floor_frame is not None else frames[0]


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
    recent_items = []
    if request.user.is_authenticated:
        recent_list = list(
            VideoAnalysis.objects.filter(user=request.user).order_by('-created_at', '-id')[:3]
        )
        latest_jobs = {}
        if recent_list:
            for job in AnalysisJob.objects.filter(analysis_id__in=[a.id for a in recent_list]).order_by('analysis_id', '-updated_at'):
                if job.analysis_id not in latest_jobs:
                    latest_jobs[job.analysis_id] = job
        for a in recent_list:
            job = latest_jobs.get(a.id)
            if a.is_analyzed:
                status_label, status_cls = 'Ready', 'bg-success'
            elif job and job.status in ('starting', 'running'):
                status_label, status_cls = 'Analyzing', 'bg-info text-dark'
            elif job and job.status == 'queued':
                status_label, status_cls = 'Queued', 'bg-warning text-dark'
            elif job and job.status == 'error':
                status_label, status_cls = 'Failed', 'bg-danger'
            else:
                status_label, status_cls = 'Not started', 'bg-secondary'
            recent_items.append({
                'analysis': a,
                'status_label': status_label,
                'status_cls': status_cls,
            })
        recent_qs = recent_list
    else:
        recent_qs = VideoAnalysis.objects.none()
    context = {
        'recent_analyses': recent_qs,
        'recent_items': recent_items,
    }
    return render(request, 'analyzer/index.html', context)

def _get_hourly_upload_quota(user) -> dict:
    """Return DB-backed hourly video upload quota stats for `user`."""
    limit = max(0, int(getattr(settings, 'MAX_UPLOADS_PER_HOUR', 10)))
    if limit <= 0:
        return {'limit': 0, 'used': 0, 'remaining': None, 'retry_after_sec': 0}

    now = timezone.now()
    cutoff = now - timedelta(hours=1)
    recent_qs = VideoAnalysis.objects.filter(user=user, created_at__gte=cutoff).order_by('created_at')
    used = recent_qs.count()
    remaining = max(0, limit - used)
    retry_after_sec = 0
    if used >= limit:
        oldest = recent_qs.values_list('created_at', flat=True).first()
        if oldest is not None:
            retry_after_sec = max(60, int((oldest + timedelta(hours=1) - now).total_seconds()))
        else:
            retry_after_sec = 3600
    return {
        'limit': limit,
        'used': used,
        'remaining': remaining,
        'retry_after_sec': retry_after_sec,
    }


@login_required # Require login for upload
def upload_video(request):
    """Handle video upload and initial analysis configuration with SHA-256 deduplication and hourly limits."""
    quota = _get_hourly_upload_quota(request.user)
    upload_limit_error = None
    if request.method == 'POST':
        if quota['limit'] > 0 and quota['used'] >= quota['limit']:
            wait_min = max(1, math.ceil(quota['retry_after_sec'] / 60))
            upload_limit_error = (
                f"Upload limit reached ({quota['limit']} videos per hour). "
                f"Try again in about {wait_min} minute{'s' if wait_min != 1 else ''}."
            )
            form = VideoUploadForm()
            resp = render(
                request,
                'analyzer/upload.html',
                {'form': form, 'upload_quota': quota, 'upload_limit_error': upload_limit_error},
                status=429,
            )
            resp['Retry-After'] = str(quota['retry_after_sec'])
            return resp

        if quota['limit'] > 0:
            ip = _get_client_ip(request)
            if _is_rate_limited(f'rl:upload_ip:{ip}', limit=quota['limit'] * 2, window_sec=3600):
                upload_limit_error = (
                    "Too many video uploads from this network this hour. Please try again later."
                )
                form = VideoUploadForm()
                resp = render(
                    request,
                    'analyzer/upload.html',
                    {'form': form, 'upload_quota': quota, 'upload_limit_error': upload_limit_error},
                    status=429,
                )
                resp['Retry-After'] = '3600'
                return resp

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
        initial = {}
        preset_shot = (request.GET.get('shot_type') or '').strip().lower()
        if preset_shot in _VALID_SHOT_TYPES:
            initial['shot_type'] = preset_shot
        form = VideoUploadForm(initial=initial)
    
    return render(
        request,
        'analyzer/upload.html',
        {'form': form, 'upload_quota': quota, 'upload_limit_error': upload_limit_error},
    )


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
    is_game_analysis = (analysis.shot_type == 'game_analysis')
    rally_stats = build_rally_tactical_summary(summary) if is_game_analysis else None
    rally_shot_breakdown = []
    if is_game_analysis and isinstance(rally_stats, dict):
        counts = rally_stats.get('stroke_type_counts') or {}
        total_cnt = max(1, sum(int(v) for v in counts.values() if isinstance(v, (int, float))))
        for stype, scount in sorted(counts.items(), key=lambda kv: (-int(kv[1]), kv[0])):
            cnt = int(scount)
            rally_shot_breakdown.append({
                'type': stype,
                'label': STROKE_TYPE_LABELS.get(stype, stype.replace('_', ' ').title()),
                'count': cnt,
                'pct': round(100.0 * cnt / total_cnt, 1),
            })

    with _running_lock:
        run_entry = running_analyses.get(str_analysis_id)
    is_actually_running = bool(
        run_entry and run_entry.get('status') in ('starting', 'running') and not analysis.is_analyzed
    )

    rally_strokes_all = []
    rally_strokes_near = []
    rally_strokes_far = []
    zone_dist = ((summary.get('court_world_3d') or {}).get('zone_distribution')) or {}
    top_court_zones = (
        sorted(
            ((k, v) for k, v in zone_dist.items() if isinstance(v, (int, float))),
            key=lambda kv: -float(kv[1]),
        )[:3]
        if isinstance(zone_dist, dict) and zone_dist
        else []
    )
    if is_game_analysis:
        raw_strokes = (summary.get('rally_analysis') or {}).get('strokes') or []
        for st in raw_strokes:
            if not isinstance(st, dict):
                continue
            item = dict(st)
            item['family_cls'] = get_stroke_family_css_class(str(item.get('stroke_type') or ''))
            rally_strokes_all.append(item)
            role = str(item.get('player_role') or '').strip().lower()
            if role == 'near':
                rally_strokes_near.append(item)
            elif role == 'far':
                rally_strokes_far.append(item)

    context = {
        'analysis': analysis,
        'is_running': is_actually_running,
        'MEDIA_URL': settings.MEDIA_URL,  # Add MEDIA_URL for HLS streaming paths
        'parsed_feedback': parsed_feedback,
        'total_shot_duration': total_shot_duration,
        'hit_footwork': hit_footwork,
        'overlay_telemetry': overlay_telemetry,
        'is_game_analysis': is_game_analysis,
        'rally_stats': rally_stats,
        'rally_shot_breakdown': rally_shot_breakdown,
        'rally_strokes_all': rally_strokes_all,
        'rally_strokes_near': rally_strokes_near,
        'rally_strokes_far': rally_strokes_far,
        'top_court_zones': top_court_zones,
        'shot_groups': VideoAnalysis.SHOT_GROUPS,
    }
    return render(request, 'analyzer/analysis_detail.html', context)

@login_required  # Require login to view history
def analysis_history(request):
    """Display user's analysis history with shot-type filter, metric previews, and pagination."""
    selected_shot = _normalize_shot_filter(request.GET.get('shot_type'))

    qs = VideoAnalysis.objects.filter(user=request.user).order_by('-created_at', '-id')
    if selected_shot != 'all':
        qs = qs.filter(shot_type=selected_shot)

    paginator = Paginator(qs, 15)
    page_obj = paginator.get_page(request.GET.get('page'))
    rows = []
    for a in page_obj.object_list:
        metrics = _extract_session_metrics(a) if a.is_analyzed else None
        rows.append({'analysis': a, 'metrics': metrics})

    return render(request, 'analyzer/history.html', {
        'analyses': page_obj.object_list,
        'rows': rows,
        'page_obj': page_obj,
        'selected_shot': selected_shot,
        'shot_groups': VideoAnalysis.SHOT_GROUPS,
        'shot_choices': [
            ('all', 'All'),
            ('game_analysis', 'Game / Match'),
            ('smash', 'Smash'),
            ('clear', 'Clear'),
            ('drop_shot', 'Drop Shot'),
        ],
    })


@login_required
def start_analysis(request, analysis_id):
    """Start the analysis process for a video owned by the current user."""
    import json
    from .services.court_calibration_service import compute_homography

    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    if _is_rate_limited(f'rl:start:{request.user.id}', limit=10, window_sec=60):
        return JsonResponse({'status': 'error', 'message': 'Too many requests. Please wait a minute.'}, status=429)

    max_runs_hr = max(0, int(getattr(settings, 'MAX_ANALYSES_PER_HOUR', 15)))
    if max_runs_hr > 0:
        now = timezone.now()
        cutoff = now - timedelta(hours=1)
        recent_jobs = AnalysisJob.objects.filter(
            analysis__user=request.user,
            created_at__gte=cutoff,
        ).order_by('created_at')
        if recent_jobs.count() >= max_runs_hr:
            oldest_ts = recent_jobs.values_list('created_at', flat=True).first()
            retry_sec = (
                max(60, int(((oldest_ts + timedelta(hours=1)) - now).total_seconds()))
                if oldest_ts is not None
                else 3600
            )
            wait_min = max(1, math.ceil(retry_sec / 60))
            resp = JsonResponse(
                {'status': 'error', 'message': f'Hourly analysis limit reached ({max_runs_hr}/hour). Try again in ~{wait_min} min.'},
                status=429,
            )
            resp['Retry-After'] = str(retry_sec)
            return resp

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
    if payload.get('court_region') in _VALID_COURT_REGIONS:
        analysis.court_region = payload['court_region']
        update_fields.append('court_region')
    if payload.get('dominant_hand') in _VALID_DOMINANT_HANDS:
        analysis.dominant_hand = payload['dominant_hand']
        update_fields.append('dominant_hand')
    if payload.get('shot_type') in _VALID_SHOT_TYPES:
        analysis.shot_type = payload['shot_type']
        update_fields.append('shot_type')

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
    
    worker_mode = os.environ.get('ANALYSIS_WORKER_MODE', 'inline').strip().lower()
    if worker_mode == 'external':
        job = AnalysisJob.objects.create(
            analysis=analysis,
            status='queued',
            progress=0,
            message='Queued for background worker...',
        )
        return JsonResponse({
            'status': 'started',
            'job_id': job.id,
            'worker_mode': 'external',
            'message': 'Analysis queued for background worker',
        })

    # Create DB-persisted job record & live handle
    job = AnalysisJob.objects.create(
        analysis=analysis,
        status='starting',
        progress=0,
        message='Initializing analysis...',
    )
    analyzer = DjangoVideoAnalysisApp(analysis)

    def _on_progress(prog: int, msg: str) -> None:
        AnalysisJob.objects.filter(pk=job.pk).update(
            status='running',
            progress=max(0, min(100, int(prog))),
            message=str(msg)[:255],
            updated_at=timezone.now(),
        )

    def _check_stop() -> bool:
        return bool(AnalysisJob.objects.filter(pk=job.pk, stop_requested=True).exists())

    analyzer.progress_callback = _on_progress
    analyzer.stop_check_callback = _check_stop
    
    # Store live handle in running analyses - ensure the key is a string
    str_analysis_id = str(analysis_id)
    with _running_lock:
        running_analyses[str_analysis_id] = {
            'analyzer': analyzer,
            'job_id': job.id,
            'progress': 0,
            'status': 'starting',
            'message': 'Initializing analysis...',
            'updated_at': time.time(),
        }
    
    # Submit to bounded worker pool instead of spawning unbounded threads
    ANALYSIS_EXECUTOR.submit(run_analysis_thread, analysis_id, analyzer, job.id)
    
    return JsonResponse({
        'status': 'started',
        'job_id': job.id,
        'message': 'Analysis started successfully'
    })


def _run_deferred_feedback(analysis_id: int, keyframe_paths: dict) -> None:
    """Generate local Qwen3.5-4B Vision coaching asynchronously after video/metrics are saved."""
    aid = int(analysis_id)
    with _running_lock:
        _active_feedback_ids.add(aid)
    try:
        analysis = VideoAnalysis.objects.filter(pk=analysis_id).first()
        if analysis is None or not isinstance(analysis.analysis_summary, dict):
            return
        summary = dict(analysis.analysis_summary)
        if summary.get('status') != 'complete':
            return
        try:
            ai_feedback = generate_feedback(summary, keyframe_images=keyframe_paths or None)
            summary['ai_feedback'] = ai_feedback
            summary['ai_feedback_status'] = 'ready'
        except Exception:
            logger.exception("Async AI feedback generation failed for analysis %s", analysis_id)
            summary['ai_feedback'] = "Could not generate AI feedback due to an error."
            summary['ai_feedback_status'] = 'error'
        analysis.analysis_summary = summary
        analysis.save(update_fields=['analysis_summary', 'updated_at'])
    except Exception:
        logger.exception("Unhandled error persisting async AI feedback for analysis %s", analysis_id)
    finally:
        with _running_lock:
            _active_feedback_ids.discard(aid)


def run_analysis_thread(analysis_id, analyzer, job_id=None):
    """Run the analysis in a bounded background worker, persisting status to AnalysisJob."""
    str_analysis_id = str(analysis_id)
    
    try:
        logger.info("Starting analysis worker for ID: %s (job=%s)", str_analysis_id, job_id)
        if job_id is not None:
            AnalysisJob.objects.filter(pk=job_id).update(status='running', updated_at=timezone.now())
        with _running_lock:
            if str_analysis_id in running_analyses:
                running_analyses[str_analysis_id]['status'] = 'running'
                running_analyses[str_analysis_id]['updated_at'] = time.time()
        
        result = analyzer.analyze_video(defer_ai_feedback=True)
        
        if result.get('status') == 'complete':
            summary = result.get('summary') or {}
            if summary.get('status') == 'complete':
                _submit_feedback_job(analysis_id, result.get('keyframe_paths') or {})
            if job_id is not None:
                AnalysisJob.objects.filter(pk=job_id).update(
                    status='completed',
                    progress=100,
                    message='Analysis completed successfully',
                    updated_at=timezone.now(),
                )
            with _running_lock:
                if str_analysis_id in running_analyses:
                    running_analyses[str_analysis_id]['status'] = 'completed'
                    running_analyses[str_analysis_id]['message'] = 'Analysis completed successfully'
                    running_analyses[str_analysis_id]['updated_at'] = time.time()
            time.sleep(5)
            with _running_lock:
                running_analyses.pop(str_analysis_id, None)
        else:
            err_msg = str(result.get('message', 'Analysis failed'))[:255]
            if job_id is not None:
                AnalysisJob.objects.filter(pk=job_id).update(
                    status='error',
                    message=err_msg,
                    updated_at=timezone.now(),
                )
            with _running_lock:
                if str_analysis_id in running_analyses:
                    running_analyses[str_analysis_id]['status'] = 'error'
                    running_analyses[str_analysis_id]['message'] = err_msg
                    running_analyses[str_analysis_id]['updated_at'] = time.time()
            
    except Exception:
        logger.exception("Unhandled error in analysis worker for ID %s", str_analysis_id)
        if job_id is not None:
            AnalysisJob.objects.filter(pk=job_id).update(
                status='error',
                message='Analysis failed due to an internal error.',
                updated_at=timezone.now(),
            )
        with _running_lock:
            if str_analysis_id in running_analyses:
                running_analyses[str_analysis_id]['status'] = 'error'
                running_analyses[str_analysis_id]['message'] = 'Analysis failed due to an internal error.'
                running_analyses[str_analysis_id]['updated_at'] = time.time()


@login_required
def analysis_progress(request, analysis_id):
    """Get progress from live worker handle or DB-persisted AnalysisJob (survives restarts)."""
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
                    'message': analyzer.status_message,
                    'job_id': analyzer_data.get('job_id'),
                })
            return JsonResponse({
                'status': 'error',
                'progress': 0,
                'message': 'Analysis configuration error'
            })

        # Fallback to latest DB-persisted AnalysisJob (handles server restarts / multi-worker)
        latest_job = AnalysisJob.objects.filter(analysis=analysis).first()
        if latest_job is not None:
            age_sec = (timezone.now() - latest_job.updated_at).total_seconds()
            if latest_job.status in ('starting', 'running', 'queued') and age_sec > _ORPHAN_JOB_TIMEOUT_SEC:
                latest_job.status = 'error'
                latest_job.message = 'Analysis job expired after server restart. Please retry.'
                latest_job.save(update_fields=['status', 'message', 'updated_at'])
            resp = {
                'status': latest_job.status,
                'progress': latest_job.progress,
                'message': latest_job.message,
                'job_id': latest_job.id,
            }
            if latest_job.status == 'completed':
                resp['progress'] = 100
                resp['result_url'] = reverse('analyzer:analysis_detail', args=[analysis_id])
            return JsonResponse(resp)
        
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
def analysis_feedback(request, analysis_id):
    """Return async AI coaching status & parsed sections for an owned analysis."""
    analysis = _get_owned_analysis(request, analysis_id)
    summary = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
    raw_fb = summary.get('ai_feedback') or ''
    fb_status = summary.get('ai_feedback_status')
    if not fb_status:
        fb_status = 'ready' if raw_fb else 'pending'
    if fb_status == 'pending' and not raw_fb:
        with _running_lock:
            is_live = int(analysis.id) in _active_feedback_ids
        age_sec = (timezone.now() - analysis.updated_at).total_seconds()
        if not is_live and age_sec > _ORPHAN_FEEDBACK_TIMEOUT_SEC:
            raw_fb = 'Previous AI coaching job was interrupted before finishing. Click Regenerate AI to run it now.'
            fb_status = 'error'
            updated_summary = dict(summary)
            updated_summary['ai_feedback_status'] = 'error'
            updated_summary['ai_feedback'] = raw_fb
            analysis.analysis_summary = updated_summary
            analysis.save(update_fields=['analysis_summary', 'updated_at'])
    parsed = parse_coaching_feedback(raw_fb) if (fb_status == 'ready' and raw_fb) else None
    return JsonResponse({
        'status': fb_status,
        'ai_feedback': raw_fb,
        'parsed_feedback': parsed,
    })


@login_required
def regenerate_feedback(request, analysis_id):
    """Re-run local AI coaching feedback asynchronously using saved metrics and keyframes."""
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    if _is_rate_limited(f'rl:regen:{request.user.id}', limit=10, window_sec=60):
        return JsonResponse({'status': 'error', 'message': 'Too many requests. Please wait a minute.'}, status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    summary = dict(analysis.analysis_summary) if isinstance(analysis.analysis_summary, dict) else {}
    if not analysis.is_analyzed or summary.get('status') != 'complete':
        return JsonResponse({'status': 'error', 'message': 'Analysis must be completed first.'}, status=400)

    summary['ai_feedback'] = ''
    summary['ai_feedback_status'] = 'pending'
    analysis.analysis_summary = summary
    analysis.save(update_fields=['analysis_summary', 'updated_at'])

    keyframe_paths = {}
    for phase, field_name in (
        ('pre_hit', 'pre_hit_frame'),
        ('hit', 'hit_frame'),
        ('follow_through', 'follow_through_frame'),
    ):
        field_file = getattr(analysis, field_name, None)
        if field_file and getattr(field_file, 'name', None):
            try:
                if os.path.isfile(field_file.path):
                    keyframe_paths[phase] = field_file.path
            except Exception:
                continue

    _submit_feedback_job(analysis.id, keyframe_paths)
    return JsonResponse({'status': 'pending', 'message': 'Regenerating AI coaching feedback...'})


@login_required
def export_report(request, analysis_id):
    """Export an owned analysis report as downloadable JSON or printable HTML/PDF view."""
    import json

    analysis = _get_owned_analysis(request, analysis_id)
    summary = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
    dominant_hand = str(summary.get('dominant_hand') or analysis.dominant_hand or 'right')
    parsed_feedback = parse_coaching_feedback(summary.get('ai_feedback', ''))
    fw_phases = ((summary.get('footwork_3d') or {}).get('phases')) or {}
    hit_footwork = fw_phases.get('hit') or fw_phases.get('pre_hit')

    fmt = (request.GET.get('format') or 'json').strip().lower()
    if fmt == 'print':
        is_game = (analysis.shot_type == 'game_analysis')
        return render(request, 'analyzer/print_report.html', {
            'analysis': analysis,
            'summary': summary,
            'dominant_hand': dominant_hand,
            'parsed_feedback': parsed_feedback,
            'hit_footwork': hit_footwork,
            'is_game_analysis': is_game,
            'rally_stats': build_rally_tactical_summary(summary) if is_game else None,
        })

    report = {
        'id': analysis.id,
        'title': analysis.title or f"Analysis #{analysis.id}",
        'created_at': analysis.created_at.isoformat(),
        'shot_type': analysis.shot_type,
        'shot_type_display': analysis.get_shot_type_display(),
        'dominant_hand': dominant_hand,
        'angles': summary.get('angles'),
        'ideal_angles': summary.get('ideal_angles'),
        'angle_differences': summary.get('angle_differences'),
        'timing': summary.get('timing'),
        'footwork_3d': summary.get('footwork_3d'),
        'shuttle_physics': summary.get('shuttle_physics'),
        'court_world_3d': summary.get('court_world_3d'),
        'rally_analysis': summary.get('rally_analysis'),
        'ai_feedback': summary.get('ai_feedback', ''),
        'parsed_feedback': parsed_feedback,
    }
    resp = HttpResponse(json.dumps(report, indent=2), content_type='application/json')
    resp['Content-Disposition'] = f'attachment; filename="analysis_{analysis.id}_report.json"'
    resp['X-Content-Type-Options'] = 'nosniff'
    return resp


@login_required
def stop_analysis(request, analysis_id):
    """Stop a running analysis owned by the current user (signals both live worker and DB job)."""
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'POST required'}, status=405)

    analysis = _get_owned_analysis(request, analysis_id)
    str_analysis_id = str(analysis_id)
    with _running_lock:
        entry = running_analyses.get(str_analysis_id)

    db_updated = AnalysisJob.objects.filter(
        analysis=analysis,
        status__in=('queued', 'starting', 'running'),
    ).update(stop_requested=True, message='Stop requested...', updated_at=timezone.now())

    if not entry and not db_updated:
        return JsonResponse({
            'status': 'error',
            'message': 'No analysis running with this ID'
        })

    msg = 'Stop requested. Analysis will finish soon...'
    if entry and 'analyzer' in entry:
        msg = entry['analyzer'].request_stop()

    return JsonResponse({
        'status': 'stopping',
        'message': msg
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

def _get_client_ip(request) -> str:
    if getattr(settings, 'BEHIND_PROXY', False):
        cf_ip = (request.META.get('HTTP_CF_CONNECTING_IP') or '').strip()
        if cf_ip:
            return cf_ip
        xff = (request.META.get('HTTP_X_FORWARDED_FOR') or '').strip()
        if xff:
            first_ip = xff.split(',', 1)[0].strip()
            if first_ip:
                return first_ip
    return (request.META.get('REMOTE_ADDR') or 'unknown').strip()


def _get_hourly_signup_status() -> dict:
    """Return site-wide rolling 1-hour sign-up quota status from SiteSecuritySettings."""
    cfg = SiteSecuritySettings.get_solo()
    limit = max(
        SiteSecuritySettings.MIN_SIGNUPS_PER_HOUR,
        min(SiteSecuritySettings.MAX_SIGNUPS_PER_HOUR_CEILING, int(cfg.max_signups_per_hour)),
    )
    now = timezone.now()
    cutoff = now - timedelta(hours=1)
    recent_qs = User.objects.filter(
        date_joined__gte=cutoff,
        is_staff=False,
        is_superuser=False,
    ).order_by('date_joined')
    used = recent_qs.count()
    limited = used >= limit
    retry_after_sec = 0
    if limited:
        oldest = recent_qs.values_list('date_joined', flat=True).first()
        if oldest is not None:
            retry_after_sec = max(60, int((oldest + timedelta(hours=1) - now).total_seconds()))
        else:
            retry_after_sec = 3600
    return {
        'limit': limit,
        'used': used,
        'limited': limited,
        'retry_after_sec': retry_after_sec,
    }


def signup(request):
    """Handle user registration with per-IP burst throttling and admin-configurable hourly cap (max 100)."""
    next_url = (request.POST.get('next') or request.GET.get('next') or '').strip()
    signup_status = _get_hourly_signup_status()
    signup_limit_error = None
    if request.method == 'POST':
        ip = _get_client_ip(request)
        if _is_rate_limited(f'rl:signup:{ip}', limit=10, window_sec=300):
            return HttpResponse('Too many signup attempts. Please try again later.', status=429)
        if signup_status['limited']:
            wait_min = max(1, math.ceil(signup_status['retry_after_sec'] / 60))
            signup_limit_error = (
                f"Sign-up limit reached for this hour. "
                f"Please try again in about {wait_min} minute{'s' if wait_min != 1 else ''}."
            )
            resp = render(
                request,
                'registration/signup.html',
                {
                    'form': SignUpForm(),
                    'next': next_url,
                    'signup_limited': True,
                    'signup_limit_error': signup_limit_error,
                },
                status=429,
            )
            resp['Retry-After'] = str(signup_status['retry_after_sec'])
            return resp
        form = SignUpForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registration successful. You are now logged in.")
            if next_url and url_has_allowed_host_and_scheme(
                url=next_url,
                allowed_hosts={request.get_host()},
                require_https=request.is_secure(),
            ):
                return redirect(next_url)
            return redirect('analyzer:home')
        else:
            messages.error(request, "Please correct the errors below.")
    else:
        form = SignUpForm()
    return render(
        request,
        'registration/signup.html',
        {
            'form': form,
            'next': next_url,
            'signup_limited': signup_status['limited'],
            'signup_limit_error': signup_limit_error,
        },
    )


@login_required
def detect_court(request, analysis_id):
    """Inspect initial video frames to detect white court lines / top-angle view and propose 4 corners."""
    from .services.court_calibration_service import detect_white_line_court

    if _is_rate_limited(f'rl:court:{request.user.id}', limit=15, window_sec=60):
        return JsonResponse({'status': 'error', 'message': 'Too many requests. Please wait a minute.'}, status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    if not analysis.input_video:
        return JsonResponse({'status': 'error', 'message': 'No input video'}, status=400)

    floor_frame = _extract_video_floor_frame(analysis.input_video.path, max_frames=45)
    if floor_frame is None:
        return JsonResponse({'status': 'error', 'message': 'Could not read video frame'}, status=500)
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

    if _is_rate_limited(f'rl:firstframe:{request.user.id}', limit=15, window_sec=60):
        return HttpResponse('Too many requests. Please wait a minute.', status=429)

    analysis = _get_owned_analysis(request, analysis_id)
    if not analysis.input_video:
        raise Http404("No input video")

    floor_frame = _extract_video_floor_frame(analysis.input_video.path, max_frames=30)
    if floor_frame is None:
        raise Http404("Could not read video frame")
    ok, buf = cv2.imencode('.jpg', floor_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise Http404("Could not encode frame")
    resp = HttpResponse(buf.tobytes(), content_type='image/jpeg')
    resp['X-Content-Type-Options'] = 'nosniff'
    return resp


def _reproject_rally_with_court_world(data: dict, world, old_homography=None):
    """
    Re-project stored rally court coordinates from `old_homography` into `world`
    via M = H_new @ inv(H_old) without losing multi-player tracks, and recompute
    the final stroke's floor-impact landing point from shuttle telemetry when present.
    """
    import copy
    import cv2
    import numpy as np
    from .services.shuttle_trajectory_service import (
        _depth_band,
        _find_final_floor_impact,
        filter_and_smooth_trajectory,
    )

    rally_src = data.get('rally_analysis')
    if not isinstance(rally_src, dict):
        return None
    if not old_homography:
        return None

    try:
        h_old = np.asarray(old_homography, dtype=np.float64)
        h_new = np.asarray(world.homography, dtype=np.float64)
        if h_old.shape != (3, 3) or h_new.shape != (3, 3):
            return None
        remap = h_new @ np.linalg.inv(h_old)
        if not np.all(np.isfinite(remap)):
            return None
    except Exception:
        return None

    w_m = float(world.width_m)
    l_m = float(world.length_m)
    half_len = l_m * 0.5

    def _remap_xy(xm, ym):
        pt = np.array([[[float(xm), float(ym)]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, remap)[0, 0]
        nx, ny = float(out[0]), float(out[1])
        if not (math.isfinite(nx) and math.isfinite(ny)):
            return round(float(xm), 2), round(float(ym), 2)
        nx = float(np.clip(nx, -0.5, w_m + 0.5))
        ny = float(np.clip(ny, -0.5, l_m + 0.5))
        return round(nx, 2), round(ny, 2)

    rally = copy.deepcopy(rally_src)

    # Reproject multi-player floor positions without dropping tracks
    pos_by_role = rally.get('player_positions_by_role')
    if isinstance(pos_by_role, dict):
        for role, pts in pos_by_role.items():
            if not isinstance(pts, list):
                continue
            new_pts = []
            for p in pts:
                if isinstance(p, dict) and isinstance(p.get('x_m'), (int, float)) and isinstance(p.get('y_m'), (int, float)):
                    nx, ny = _remap_xy(p['x_m'], p['y_m'])
                    updated = dict(p)
                    updated['x_m'] = nx
                    updated['y_m'] = ny
                    new_pts.append(updated)
            pos_by_role[role] = new_pts

    # Optionally re-detect exact final floor-impact landing pixel from shuttle telemetry
    final_impact_xy = None
    ot = data.get('overlay_telemetry')
    strokes = rally.get('strokes') if isinstance(rally.get('strokes'), list) else []
    if strokes and isinstance(ot, dict) and isinstance(ot.get('frames'), list):
        raw_sh = []
        ts_list = []
        for rec in ot['frames']:
            if not isinstance(rec, dict):
                continue
            t_val = rec.get('t')
            if isinstance(t_val, (int, float)):
                ts_list.append(float(t_val))
            sh = rec.get('sh')
            if isinstance(sh, (list, tuple)) and len(sh) >= 2 and isinstance(rec.get('f'), (int, float)):
                raw_sh.append((int(rec['f']), float(sh[0]), float(sh[1])))
        if len(raw_sh) >= 4:
            dts = [ts_list[k] - ts_list[k - 1] for k in range(1, len(ts_list)) if ts_list[k] > ts_list[k - 1]]
            fps = round(1.0 / float(np.median(dts)), 2) if dts else 25.0
            fps = max(1.0, fps)
            sm_res = filter_and_smooth_trajectory(raw_sh, fps=fps)
            sm_traj = sm_res[0] if isinstance(sm_res, tuple) else sm_res
            if isinstance(sm_traj, list) and sm_traj:
                last_f = int(strokes[-1].get('frame_idx', 0))
                best_idx = min(range(len(sm_traj)), key=lambda i: abs(int(sm_traj[i]['frame_idx']) - last_f))
                impact_pt = _find_final_floor_impact(sm_traj, best_idx)
                try:
                    final_impact_xy = world.project_pixel_at_height(
                        float(impact_pt['x']), float(impact_pt['y']), z_m=0.0
                    )
                except Exception:
                    final_impact_xy = None

    new_landings = []
    for idx, st in enumerate(strokes):
        if not isinstance(st, dict):
            continue
        op = st.get('origin_point')
        origin_xy = None
        if isinstance(op, dict) and isinstance(op.get('x_m'), (int, float)) and isinstance(op.get('y_m'), (int, float)):
            origin_xy = _remap_xy(op['x_m'], op['y_m'])
            st['origin_point'] = {'x_m': origin_xy[0], 'y_m': origin_xy[1]}

        lp = st.get('landing_point')
        landing_xy = None
        if idx == len(strokes) - 1 and final_impact_xy is not None:
            landing_xy = (round(float(final_impact_xy[0]), 2), round(float(final_impact_xy[1]), 2))
            st['landing_point'] = {'x_m': landing_xy[0], 'y_m': landing_xy[1]}
        elif isinstance(lp, dict) and isinstance(lp.get('x_m'), (int, float)) and isinstance(lp.get('y_m'), (int, float)):
            landing_xy = _remap_xy(lp['x_m'], lp['y_m'])
            st['landing_point'] = {'x_m': landing_xy[0], 'y_m': landing_xy[1]}

        if origin_xy is not None:
            st['origin_depth_m'] = round(abs(origin_xy[1] - half_len), 2)
        if landing_xy is not None:
            st['target_depth_m'] = round(abs(landing_xy[1] - half_len), 2)
            st['target_depth_band'] = _depth_band(st['target_depth_m'])
        if origin_xy is not None and landing_xy is not None:
            st['direction'] = 'cross' if abs(landing_xy[0] - origin_xy[0]) >= 2.1 else 'straight'

        if landing_xy is not None:
            lp_entry = {
                'stroke_index': st.get('stroke_index', idx + 1),
                'stroke_type': st.get('stroke_type'),
                'stroke_label': st.get('stroke_label'),
                'player_role': st.get('player_role'),
                'x_m': landing_xy[0],
                'y_m': landing_xy[1],
                'target_depth_m': st.get('target_depth_m'),
                'target_depth_band': st.get('target_depth_band'),
                'direction': st.get('direction'),
            }
            if origin_xy is not None:
                lp_entry['origin_x_m'] = origin_xy[0]
                lp_entry['origin_y_m'] = origin_xy[1]
            new_landings.append(lp_entry)

    rally['landing_points'] = new_landings
    return rally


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
    old_homography = None
    if isinstance(data.get('court_calibration'), dict):
        old_homography = data['court_calibration'].get('homography')
    if not old_homography and isinstance(data.get('court_world_3d'), dict):
        old_homography = data['court_world_3d'].get('homography')

    updated_rally = None
    if court_world_data is not None and old_homography and isinstance(data.get('rally_analysis'), dict):
        try:
            updated_rally = _reproject_rally_with_court_world(data, world, old_homography=old_homography)
        except Exception:
            logger.exception("Error reprojecting rally for analysis %s", analysis_id)
            updated_rally = None

    data['court_calibration'] = {
        'points': points,
        'court_region': court_region,
        'landmark_keys': landmark_keys,
        'homography': homography,
    }
    if court_world_data is not None:
        data['court_world_3d'] = court_world_data
    if updated_rally is not None:
        data['rally_analysis'] = updated_rally
    if isinstance(data.get('overlay_telemetry'), dict) and extrapolated_lines:
        data['overlay_telemetry']['court_lines'] = extrapolated_lines
    analysis.analysis_summary = data
    analysis.court_region = court_region if court_region in _VALID_COURT_REGIONS else analysis.court_region
    analysis.save(update_fields=['analysis_summary', 'court_region'])
    resp_payload = {
        'status': 'ok',
        'homography': homography,
        'court_region': court_region,
        'landmark_keys': landmark_keys,
        'extrapolated_lines': extrapolated_lines,
        'court_world_3d': court_world_data,
        'frame_width': w_img,
        'frame_height': h_img,
    }
    if updated_rally is not None:
        resp_payload['rally_analysis'] = updated_rally
    return JsonResponse(resp_payload)


def _extract_session_metrics(analysis: VideoAnalysis) -> dict:
    """Extract normalized scalar metrics from a completed VideoAnalysis for trends/comparison."""
    summary = analysis.analysis_summary if isinstance(analysis.analysis_summary, dict) else {}
    is_rally = (analysis.shot_type == 'game_analysis')

    def _f(v):
        return round(float(v), 2) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None

    if is_rally:
        rs = build_rally_tactical_summary(summary)
        depth_dist = rs.get('depth_distribution') or {}
        dir_dist = rs.get('direction_distribution') or {}
        by_player = rs.get('by_player') or {}
        cw = summary.get('court_world_3d') or {}
        raw_strokes = (summary.get('rally_analysis') or {}).get('strokes') or []
        rally_speeds = [
            float(st['shuttle_speed_kmh'])
            for st in raw_strokes
            if isinstance(st, dict) and isinstance(st.get('shuttle_speed_kmh'), (int, float)) and math.isfinite(float(st['shuttle_speed_kmh']))
        ]
        atk_total = sum(int((b or {}).get('attacking', 0)) for b in by_player.values()) if by_player else None
        def_total = sum(int((b or {}).get('defensive', 0)) for b in by_player.values()) if by_player else None

        return {
            'id': analysis.id,
            'label': f"#{analysis.id}",
            'date': analysis.created_at.strftime('%Y-%m-%d'),
            'date_display': analysis.created_at.strftime('%b %d, %Y'),
            'shot_type': analysis.shot_type,
            'shot_type_display': analysis.get_shot_type_display(),
            'dominant_hand': str(summary.get('dominant_hand') or analysis.dominant_hand or 'right'),
            'is_rally': True,
            'pre_hit_elbow': None,
            'hit_elbow': None,
            'follow_elbow': None,
            'ideal_hit_elbow': None,
            'elbow_delta': None,
            'contact_above_head_m': None,
            'stance_width_m': None,
            'hip_shoulder_sep_deg': None,
            'prep_time_s': None,
            'follow_time_s': None,
            'total_duration_s': None,
            'shuttle_speed_kmh': round(max(rally_speeds), 1) if rally_speeds else None,
            'attack_angle_deg': None,
            'speed_source': 'rally_flight' if rally_speeds else None,
            'hit_timestamp': _f((raw_strokes[0] or {}).get('timestamp')) if raw_strokes else None,
            'stroke_count': rs.get('stroke_count'),
            'rally_duration_s': _f(rs.get('rally_duration_s')),
            'avg_stroke_interval_s': _f(rs.get('avg_stroke_interval_s')),
            'players_detected': rs.get('players_detected'),
            'avg_target_depth_m': _f(depth_dist.get('avg_target_depth_m')),
            'front_pct': _f((depth_dist.get('front') or {}).get('pct')),
            'mid_pct': _f((depth_dist.get('mid') or {}).get('pct')),
            'deep_pct': _f((depth_dist.get('deep') or {}).get('pct')),
            'straight_pct': _f((dir_dist.get('straight') or {}).get('pct')),
            'cross_pct': _f((dir_dist.get('cross') or {}).get('pct')),
            'court_travel_m': _f(cw.get('footwork_travel_m')),
            'dominant_zone': cw.get('dominant_zone'),
            'attacking_strokes': atk_total,
            'defensive_strokes': def_total,
        }

    angles = summary.get('angles') or {}
    ideal = summary.get('ideal_angles') or {}
    diffs = summary.get('angle_differences') or {}
    timing = summary.get('timing') or {}
    fw_hit = ((summary.get('footwork_3d') or {}).get('phases') or {}).get('hit') or {}
    sp = summary.get('shuttle_physics') or {}
    hit_kf = (summary.get('key_frames') or {}).get('hit') or {}

    prep = timing.get('preparation_time')
    foll = timing.get('follow_through_time')
    total_dur = None
    if isinstance(prep, (int, float)) and isinstance(foll, (int, float)):
        total_dur = round(float(prep) + float(foll), 3)

    return {
        'id': analysis.id,
        'label': f"#{analysis.id}",
        'date': analysis.created_at.strftime('%Y-%m-%d'),
        'date_display': analysis.created_at.strftime('%b %d, %Y'),
        'shot_type': analysis.shot_type,
        'shot_type_display': analysis.get_shot_type_display(),
        'dominant_hand': str(summary.get('dominant_hand') or analysis.dominant_hand or 'right'),
        'is_rally': False,
        'pre_hit_elbow': _f(angles.get('pre_hit')),
        'hit_elbow': _f(angles.get('hit')),
        'follow_elbow': _f(angles.get('follow_through')),
        'ideal_hit_elbow': _f(ideal.get('hit')),
        'elbow_delta': _f(diffs.get('hit')),
        'contact_above_head_m': _f(fw_hit.get('contact_above_head_m')),
        'stance_width_m': _f(fw_hit.get('stance_width_m')),
        'hip_shoulder_sep_deg': _f(fw_hit.get('hip_shoulder_separation_deg')),
        'prep_time_s': _f(prep),
        'follow_time_s': _f(foll),
        'total_duration_s': total_dur,
        'shuttle_speed_kmh': _f(sp.get('shuttle_speed_kmh')),
        'attack_angle_deg': _f(sp.get('attack_angle_deg')),
        'speed_source': sp.get('speed_source'),
        'hit_timestamp': _f(hit_kf.get('timestamp')),
        'stroke_count': None,
        'rally_duration_s': None,
        'avg_stroke_interval_s': None,
        'players_detected': None,
        'avg_target_depth_m': None,
        'front_pct': None,
        'mid_pct': None,
        'deep_pct': None,
        'straight_pct': None,
        'cross_pct': None,
        'court_travel_m': None,
        'dominant_zone': None,
        'attacking_strokes': None,
        'defensive_strokes': None,
    }


@login_required
def progress_dashboard(request):
    """Show longitudinal technique, footwork, and shuttle-speed (or rally/match) trends for the current user."""
    selected_shot = _normalize_shot_filter(request.GET.get('shot_type'))

    qs = VideoAnalysis.objects.filter(user=request.user, is_analyzed=True).order_by('created_at', 'id')
    if selected_shot != 'all':
        qs = qs.filter(shot_type=selected_shot)

    series = [_extract_session_metrics(a) for a in qs]
    is_rally_view = (selected_shot == 'game_analysis')
    hit_elbows = [s['hit_elbow'] for s in series if s['hit_elbow'] is not None]
    speeds = [s['shuttle_speed_kmh'] for s in series if s['shuttle_speed_kmh'] is not None]
    ideal_hits = [s['ideal_hit_elbow'] for s in series if s['ideal_hit_elbow'] is not None]

    rally_strokes = [s['stroke_count'] for s in series if s['stroke_count'] is not None]
    rally_tempos = [s['avg_stroke_interval_s'] for s in series if s['avg_stroke_interval_s'] is not None]
    rally_depths = [s['avg_target_depth_m'] for s in series if s['avg_target_depth_m'] is not None]
    rally_cross = [s['cross_pct'] for s in series if s['cross_pct'] is not None]
    rally_travels = [s['court_travel_m'] for s in series if s['court_travel_m'] is not None]
    rally_durs = [s['rally_duration_s'] for s in series if s['rally_duration_s'] is not None]

    stats = {
        'session_count': len(series),
        'avg_hit_elbow': round(sum(hit_elbows) / len(hit_elbows), 1) if hit_elbows else None,
        'latest_hit_elbow': hit_elbows[-1] if hit_elbows else None,
        'elbow_trend_delta': round(hit_elbows[-1] - hit_elbows[0], 1) if len(hit_elbows) >= 2 else None,
        'target_hit_elbow': ideal_hits[-1] if ideal_hits else (165.0 if selected_shot == 'smash' else None),
        'best_speed_kmh': round(max(speeds), 1) if speeds else None,
        'latest_speed_kmh': speeds[-1] if speeds else None,
        'latest_strokes': rally_strokes[-1] if rally_strokes else None,
        'avg_strokes': round(sum(rally_strokes) / len(rally_strokes), 1) if rally_strokes else None,
        'latest_tempo_s': rally_tempos[-1] if rally_tempos else None,
        'avg_tempo_s': round(sum(rally_tempos) / len(rally_tempos), 2) if rally_tempos else None,
        'latest_depth_m': rally_depths[-1] if rally_depths else None,
        'avg_depth_m': round(sum(rally_depths) / len(rally_depths), 2) if rally_depths else None,
        'latest_cross_pct': rally_cross[-1] if rally_cross else None,
        'avg_cross_pct': round(sum(rally_cross) / len(rally_cross), 1) if rally_cross else None,
        'latest_travel_m': rally_travels[-1] if rally_travels else None,
        'avg_travel_m': round(sum(rally_travels) / len(rally_travels), 1) if rally_travels else None,
        'latest_duration_s': rally_durs[-1] if rally_durs else None,
        'avg_duration_s': round(sum(rally_durs) / len(rally_durs), 1) if rally_durs else None,
    }

    return render(request, 'analyzer/progress.html', {
        'series': series,
        'stats': stats,
        'is_rally_view': is_rally_view,
        'selected_shot': selected_shot,
        'shot_groups': VideoAnalysis.SHOT_GROUPS,
        'shot_choices': [
            ('all', 'All Shots'),
            ('game_analysis', 'Game / Match'),
            ('smash', 'Smash'),
            ('clear', 'Clear'),
            ('drop_shot', 'Drop Shot'),
        ],
    })


@login_required
def compare_analyses(request):
    """Side-by-side synchronized comparison of two completed analyses owned by the user."""
    all_completed = list(
        VideoAnalysis.objects.filter(user=request.user, is_analyzed=True).order_by('-created_at', '-id')
    )

    raw_a = (request.GET.get('a') or '').strip()
    raw_b = (request.GET.get('b') or '').strip()

    analysis_a = None
    analysis_b = None
    if raw_a:
        try:
            analysis_a = _get_owned_analysis(request, int(raw_a))
        except ValueError:
            raise Http404("Invalid analysis ID")
    if raw_b:
        try:
            analysis_b = _get_owned_analysis(request, int(raw_b))
        except ValueError:
            raise Http404("Invalid analysis ID")

    if analysis_a is None and len(all_completed) >= 2:
        analysis_a = all_completed[1]
    elif analysis_a is None and len(all_completed) == 1:
        analysis_a = all_completed[0]
    if analysis_b is None and len(all_completed) >= 1:
        analysis_b = all_completed[0]

    metrics_a = _extract_session_metrics(analysis_a) if analysis_a else None
    metrics_b = _extract_session_metrics(analysis_b) if analysis_b else None

    both_rally = bool(analysis_a and analysis_b and analysis_a.shot_type == 'game_analysis' and analysis_b.shot_type == 'game_analysis')
    if both_rally:
        metric_specs = [
            ('Strokes in Rally', 'stroke_count', '', 'neutral'),
            ('Rally Duration', 'rally_duration_s', 's', 'neutral'),
            ('Rally Tempo', 'avg_stroke_interval_s', 's/shot', 'lower'),
            ('Avg Shot Depth', 'avg_target_depth_m', 'm', 'higher'),
            ('Deep Shot Share', 'deep_pct', '%', 'higher'),
            ('Cross-Court Share', 'cross_pct', '%', 'higher'),
            ('Court Travel', 'court_travel_m', 'm', 'neutral'),
            ('Peak Rally Speed', 'shuttle_speed_kmh', ' km/h', 'higher'),
        ]
    else:
        metric_specs = [
            ('Hit Elbow Extension', 'hit_elbow', '°', 'higher'),
            ('Pre-Hit Elbow Angle', 'pre_hit_elbow', '°', 'neutral'),
            ('Follow-Through Elbow', 'follow_elbow', '°', 'neutral'),
            ('Contact Above Head', 'contact_above_head_m', 'm', 'higher'),
            ('Stance Width', 'stance_width_m', 'm', 'higher'),
            ('Hip-Shoulder Twist', 'hip_shoulder_sep_deg', '°', 'higher'),
            ('Total Shot Duration', 'total_duration_s', 's', 'neutral'),
            ('Shuttle Launch Speed', 'shuttle_speed_kmh', ' km/h', 'higher'),
            ('Attack Angle', 'attack_angle_deg', '°', 'neutral'),
        ]
    comparison_rows = []
    if metrics_a and metrics_b:
        for label, key, unit, better_dir in metric_specs:
            va = metrics_a.get(key)
            vb = metrics_b.get(key)
            delta = round(float(vb) - float(va), 2) if (va is not None and vb is not None) else None
            trend = 'neutral'
            if delta is not None and abs(delta) > 1e-6:
                if better_dir == 'higher':
                    trend = 'improved' if delta > 0 else 'regressed'
                elif better_dir == 'lower':
                    trend = 'improved' if delta < 0 else 'regressed'
            comparison_rows.append({
                'metric': label,
                'val_a': va,
                'val_b': vb,
                'delta': delta,
                'unit': unit,
                'trend': trend,
            })

    return render(request, 'analyzer/compare.html', {
        'all_completed': all_completed,
        'analysis_a': analysis_a,
        'analysis_b': analysis_b,
        'metrics_a': metrics_a,
        'metrics_b': metrics_b,
        'comparison_rows': comparison_rows,
    })
