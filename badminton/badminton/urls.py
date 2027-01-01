"""
URL configuration for badminton project.
"""

import mimetypes
import os
import re

from django.conf import settings
from django.contrib import admin
from django.contrib.auth.views import LoginView
from django.core.cache import cache
from django.core.exceptions import SuspiciousFileOperation
from django.db import connection
from django.http import FileResponse, Http404, HttpResponse, JsonResponse, StreamingHttpResponse
from django.urls import include, path, re_path
from django.utils._os import safe_join
from analyzer import views as analyzer_views

_RANGE_RE = re.compile(r'^bytes=(\d*)-(\d*)$')
_ALLOWED_MEDIA_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.jpg', '.jpeg', '.png', '.webp'}
_MEDIA_SANDBOX_CSP = "default-src 'none'; media-src 'self'; img-src 'self'; sandbox"


def _client_ip(request) -> str:
    """Resolve visitor IP safely, honoring proxy headers only when BEHIND_PROXY is enabled."""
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


def healthz(request):
    """Lightweight DB connectivity probe without exposing backend stack details."""
    try:
        connection.ensure_connection()
        return JsonResponse({'status': 'ok'}, status=200)
    except Exception:
        return JsonResponse({'status': 'error'}, status=503)


class RateLimitedLoginView(LoginView):
    """LoginView with per-IP brute-force POST throttling (10 attempts per 5 minutes)."""

    def post(self, request, *args, **kwargs):
        ip = _client_ip(request)
        key = f'rl:login:{ip}'
        count = cache.get(key, 0)
        if count >= 10:
            return HttpResponse('Too many login attempts. Please try again later.', status=429)
        cache.set(key, count + 1, timeout=300)
        return super().post(request, *args, **kwargs)


def rate_limited_admin_login(request, extra_context=None):
    """Rate-limit Django admin login POST attempts (10 per 5 minutes per IP)."""
    if request.method == 'POST':
        ip = _client_ip(request)
        key = f'rl:admin_login:{ip}'
        count = cache.get(key, 0)
        if count >= 10:
            return HttpResponse('Too many login attempts. Please try again later.', status=429)
        cache.set(key, count + 1, timeout=300)
    return admin.site.login(request, extra_context=extra_context)


def _file_chunk_iterator(file_path: str, offset: int, length: int, chunk_size: int = 65536):
    with open(file_path, 'rb') as f:
        f.seek(offset)
        remaining = length
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def serve_media_range(request, path):
    """
    Serve media files with full HTTP Range (206) support for video scrubbing.
    In production (DEBUG=False), serving is disabled unless SERVE_MEDIA=True
    and the caller is authenticated.
    """
    if not settings.DEBUG:
        if not getattr(settings, 'SERVE_MEDIA', False) or not request.user.is_authenticated:
            raise Http404("Media serving is disabled when DEBUG is False.")

    try:
        full_path = safe_join(settings.MEDIA_ROOT, path)
    except (ValueError, SuspiciousFileOperation):
        raise Http404("Invalid media path.")

    norm_rel = path.replace('\\', '/').lstrip('/')
    norm_rel_low = norm_rel.lower()
    if norm_rel_low == 'models' or norm_rel_low.startswith('models/'):
        raise Http404("Media file not found.")

    ext = os.path.splitext(full_path)[1].lower()
    if ext not in _ALLOWED_MEDIA_EXTENSIONS:
        raise Http404("Media file not found.")

    if not settings.DEBUG and not request.user.is_staff:
        from django.db.models import Q
        from analyzer.models import VIDEO_FILE_FIELDS, VideoAnalysis

        owner_q = Q()
        for field_name in VIDEO_FILE_FIELDS:
            owner_q |= Q(**{field_name: norm_rel})
        if not VideoAnalysis.objects.filter(user=request.user).filter(owner_q).exists():
            raise Http404("Media file not found.")

    if not os.path.isfile(full_path):
        raise Http404("Media file not found.")

    content_type, _ = mimetypes.guess_type(full_path)
    content_type = content_type or 'application/octet-stream'
    file_size = os.path.getsize(full_path)
    range_header = request.META.get('HTTP_RANGE', '').strip()

    if range_header:
        match = _RANGE_RE.match(range_header)
        if not match:
            resp = HttpResponse(status=416)
            resp['Content-Range'] = f'bytes */{file_size}'
            return resp

        start_str, end_str = match.groups()
        if not start_str and not end_str:
            resp = HttpResponse(status=416)
            resp['Content-Range'] = f'bytes */{file_size}'
            return resp

        if start_str == '':
            # Suffix range: bytes=-N
            suffix_len = int(end_str)
            if suffix_len <= 0 or file_size == 0:
                resp = HttpResponse(status=416)
                resp['Content-Range'] = f'bytes */{file_size}'
                return resp
            first_byte = max(0, file_size - suffix_len)
            last_byte = file_size - 1
        else:
            first_byte = int(start_str)
            last_byte = int(end_str) if end_str else file_size - 1
            last_byte = min(last_byte, file_size - 1)

        if first_byte >= file_size or first_byte > last_byte:
            resp = HttpResponse(status=416)
            resp['Content-Range'] = f'bytes */{file_size}'
            return resp

        length = last_byte - first_byte + 1
        resp = StreamingHttpResponse(
            _file_chunk_iterator(full_path, first_byte, length),
            status=206,
            content_type=content_type,
        )
        resp['Accept-Ranges'] = 'bytes'
        resp['Content-Range'] = f'bytes {first_byte}-{last_byte}/{file_size}'
        resp['Content-Length'] = str(length)
        resp['X-Content-Type-Options'] = 'nosniff'
        resp['Cross-Origin-Resource-Policy'] = 'same-origin'
        resp['Content-Security-Policy'] = _MEDIA_SANDBOX_CSP
        return resp

    resp = FileResponse(open(full_path, 'rb'), content_type=content_type)
    resp['Accept-Ranges'] = 'bytes'
    resp['Content-Length'] = str(file_size)
    resp['X-Content-Type-Options'] = 'nosniff'
    resp['Cross-Origin-Resource-Policy'] = 'same-origin'
    resp['Content-Security-Policy'] = _MEDIA_SANDBOX_CSP
    return resp


_admin_prefix = getattr(settings, "ADMIN_URL", "admin/")

urlpatterns = [
    path("healthz/", healthz, name="healthz"),
    path(f"{_admin_prefix}login/", rate_limited_admin_login, name="admin_login_rate_limited"),
    path(_admin_prefix, admin.site.urls),
    path("accounts/login/", RateLimitedLoginView.as_view(), name="login"),
    path("accounts/signup/", analyzer_views.signup, name="signup"),
    path("accounts/", include("django.contrib.auth.urls")),
    path("", include("analyzer.urls")),
]

# Serve media files with Range support in development (gated by settings.DEBUG inside view)
media_prefix = settings.MEDIA_URL.lstrip('/')
urlpatterns += [
    re_path(rf'^{re.escape(media_prefix)}(?P<path>.*)$', serve_media_range),
]
