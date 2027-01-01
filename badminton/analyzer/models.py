"""Models for the Analyzer app."""

import hashlib
import os
import uuid
from django.db import models
from django.db.models import Q
from django.db.models.signals import post_delete
from django.dispatch import receiver
from django.contrib.auth.models import User  # Import the User model
from django.core.validators import MaxValueValidator, MinValueValidator
from django.utils.translation import gettext_lazy as _

from .services.shot_catalog import SHOT_GROUPS as CATALOG_SHOT_GROUPS, SHOT_TYPES as CATALOG_SHOT_TYPES

ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm'}
VIDEO_FILE_FIELDS = ('input_video', 'output_video', 'pre_hit_frame', 'hit_frame', 'follow_through_frame')


def _safe_video_ext(filename: str) -> str:
    ext = os.path.splitext(str(filename or ''))[1].lower().lstrip('.')
    return ext if ext in ALLOWED_VIDEO_EXTENSIONS else 'mp4'


def compute_file_sha256(file_or_path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest in streaming chunks; restores stream position if seekable."""
    hasher = hashlib.sha256()
    if isinstance(file_or_path, (str, os.PathLike)):
        with open(file_or_path, 'rb') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    pos = None
    try:
        pos = file_or_path.tell()
    except Exception:
        pos = None
    try:
        if hasattr(file_or_path, 'seek'):
            file_or_path.seek(0)
        if hasattr(file_or_path, 'chunks'):
            for chunk in file_or_path.chunks(chunk_size):
                hasher.update(chunk)
        else:
            while True:
                chunk = file_or_path.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
    finally:
        if pos is not None and hasattr(file_or_path, 'seek'):
            try:
                file_or_path.seek(pos)
            except Exception:
                pass
    return hasher.hexdigest()


def video_upload_path(instance, filename):
    """Generate a content-addressed path when video_sha256 is set, else UUID fallback."""
    ext = _safe_video_ext(filename)
    sha = (getattr(instance, 'video_sha256', '') or '').strip().lower()
    if len(sha) >= 16:
        filename = f"{sha[:16]}.{ext}"
    else:
        filename = f"{uuid.uuid4()}.{ext}"
    return f"videos/{filename}"


def output_upload_path(instance, filename):
    """Generate a unique path for analyzed videos with an allowlisted extension."""
    ext = _safe_video_ext(filename)
    filename = f"{uuid.uuid4()}.{ext}"
    return f"outputs/{filename}"


def safe_delete_unreferenced_file(storage, rel_name: str, exclude_pk=None) -> bool:
    """Delete a media file from storage only if no VideoAnalysis row references it."""
    if not storage or not rel_name:
        return False
    norm = str(rel_name).replace('\\', '/')
    alt = norm.replace('/', '\\')
    ref_query = Q()
    for field_name in VIDEO_FILE_FIELDS:
        ref_query |= Q(**{field_name: norm})
        if alt != norm:
            ref_query |= Q(**{field_name: alt})
    qs = VideoAnalysis.objects.filter(ref_query)
    if exclude_pk is not None:
        qs = qs.exclude(pk=exclude_pk)
    if qs.exists():
        return False
    try:
        storage.delete(norm)
        return True
    except Exception:
        return False


class VideoAnalysis(models.Model):
    """Model to store video analysis data."""
    
    # Shot type choices (29 single-shot variations + Game / Match Analysis)
    SHOT_GROUPS = CATALOG_SHOT_GROUPS
    SHOT_TYPES = CATALOG_SHOT_TYPES

    COURT_REGIONS = [
        ('full', 'Full Court (6.10m x 13.40m)'),
        ('half', 'Half Court (6.10m x 6.70m)'),
        ('left_rear_to_net', 'Partial Side: Left Rear Corner to Net'),
        ('right_rear_to_net', 'Partial Side: Right Rear Corner to Net'),
        ('singles_full', 'Singles Full (5.18m x 13.40m)'),
        ('singles_half', 'Singles Half (5.18m x 6.70m)'),
        ('doubles_front', 'Front Service Area (6.10m x 1.98m)'),
        ('service_box', 'Single Service Box (3.05m x 3.96m)'),
    ]

    DOMINANT_HAND_CHOICES = [
        ('right', 'Right-Handed'),
        ('left', 'Left-Handed'),
        ('auto', 'Auto-Detect'),
    ]
    
    # User association
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,  # Delete analysis if user is deleted
        related_name='video_analyses',
        verbose_name=_('User'),
        null=True,  # Allow null for now, maybe handle anonymous uploads later
        blank=True, # Allow blank in forms/admin
    )

    # Basic metadata
    title = models.CharField(max_length=255, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    # Video files
    video_sha256 = models.CharField(
        max_length=64,
        blank=True,
        default='',
        db_index=True,
        verbose_name=_('Video SHA-256'),
    )
    input_video = models.FileField(
        upload_to=video_upload_path,
        verbose_name=_('Input Video'),
    )
    output_video = models.FileField(
        upload_to=output_upload_path,
        verbose_name=_('Analyzed Video'),
        blank=True,
        null=True,
    )
    
    # Analysis configuration
    shot_type = models.CharField(
        max_length=32,
        choices=SHOT_TYPES,
        default='smash',
        verbose_name=_('Shot Type'),
    )
    dominant_hand = models.CharField(
        max_length=10,
        choices=DOMINANT_HAND_CHOICES,
        default='right',
        verbose_name=_('Dominant Hand'),
    )
    process_interval = models.PositiveIntegerField(
        default=2,
        verbose_name=_('Frame Skip Interval'),
        help_text=_('Process every Nth frame (1=all frames, higher=faster)')
    )
    source_fps = models.FloatField(
        blank=True,
        null=True,
        verbose_name=_('Source Video FPS'),
        help_text=_('Leave empty for auto-detection')
    )
    enable_3d_court_world = models.BooleanField(
        default=False,
        verbose_name=_('Enable 3D Court World Positioning'),
        help_text=_('Detect white court lines on initial frames to build a 3D floor world and track court coordinates (adds extra processing).')
    )
    court_region = models.CharField(
        max_length=20,
        choices=COURT_REGIONS,
        default='full',
        verbose_name=_('Visible Court Region'),
    )
    
    # Analysis results
    is_analyzed = models.BooleanField(default=False)
    analysis_summary = models.JSONField(blank=True, null=True)
    
    # Frame images
    pre_hit_frame = models.ImageField(
        upload_to='frames',
        blank=True,
        null=True,
        verbose_name=_('Pre-Hit Frame')
    )
    hit_frame = models.ImageField(
        upload_to='frames',
        blank=True,
        null=True,
        verbose_name=_('Hit Frame')
    )
    follow_through_frame = models.ImageField(
        upload_to='frames',
        blank=True,
        null=True,
        verbose_name=_('Follow-Through Frame')
    )
    
    class Meta:
        verbose_name = _('Video Analysis')
        verbose_name_plural = _('Video Analyses')
        ordering = ['-created_at']
    
    def __str__(self):
        """String representation of the model."""
        if self.title:
            return self.title
        return f"Analysis {self.id} - {self.shot_type}"
    
    def delete(self, *args, **kwargs):
        """Override delete to remove associated files from storage."""
        super().delete(*args, **kwargs)


@receiver(post_delete, sender=VideoAnalysis)
def cleanup_video_analysis_files(sender, instance, **kwargs):
    """Delete media files only when no other VideoAnalysis row references them."""
    for field_name in VIDEO_FILE_FIELDS:
        field_file = getattr(instance, field_name, None)
        if field_file and getattr(field_file, 'name', None):
            safe_delete_unreferenced_file(field_file.storage, field_file.name, exclude_pk=instance.pk)


class AnalysisJob(models.Model):
    """DB-persisted job record surviving server restarts and multi-worker deployments."""

    STATUS_CHOICES = [
        ('queued', 'Queued'),
        ('starting', 'Starting'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('error', 'Error'),
        ('cancelled', 'Cancelled'),
    ]

    analysis = models.ForeignKey(
        VideoAnalysis,
        on_delete=models.CASCADE,
        related_name='jobs',
        verbose_name=_('Analysis'),
    )
    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default='queued',
        db_index=True,
    )
    progress = models.PositiveSmallIntegerField(default=0)
    message = models.CharField(max_length=255, default='', blank=True)
    stop_requested = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = _('Analysis Job')
        verbose_name_plural = _('Analysis Jobs')
        ordering = ['-created_at']

    def __str__(self):
        return f"Job #{self.id} (Analysis #{self.analysis_id}) - {self.status}"


class SiteSecuritySettings(models.Model):
    """Singleton admin-managed security limits (hard-capped at 100 sign-ups/hour)."""

    DEFAULT_MAX_SIGNUPS_PER_HOUR = 10
    MIN_SIGNUPS_PER_HOUR = 1
    MAX_SIGNUPS_PER_HOUR_CEILING = 100

    max_signups_per_hour = models.PositiveSmallIntegerField(
        default=DEFAULT_MAX_SIGNUPS_PER_HOUR,
        validators=[
            MinValueValidator(MIN_SIGNUPS_PER_HOUR),
            MaxValueValidator(MAX_SIGNUPS_PER_HOUR_CEILING),
        ],
        verbose_name=_('Max Sign-Ups Per Hour'),
        help_text=_('Maximum new user registrations allowed per hour across the site (1–100).'),
    )
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = _('Site Security Settings')
        verbose_name_plural = _('Site Security Settings')

    def save(self, *args, **kwargs):
        self.pk = 1
        val = int(self.max_signups_per_hour)
        self.max_signups_per_hour = max(
            self.MIN_SIGNUPS_PER_HOUR,
            min(self.MAX_SIGNUPS_PER_HOUR_CEILING, val),
        )
        super().save(*args, **kwargs)

    @classmethod
    def get_solo(cls) -> "SiteSecuritySettings":
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj

    def __str__(self):
        return f"Site Security Settings (max {self.max_signups_per_hour} sign-ups/hr)"
