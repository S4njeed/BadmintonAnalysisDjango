"""Admin configuration for the Analyzer app."""

from datetime import timedelta

from django.contrib import admin
from django.contrib.auth.models import User
from django.utils import timezone
from .models import AnalysisJob, SiteSecuritySettings, VideoAnalysis


@admin.register(VideoAnalysis)
class VideoAnalysisAdmin(admin.ModelAdmin):
    """Admin interface for VideoAnalysis model."""

    list_display = (
        'id', 'title', 'user', 'shot_type', 'dominant_hand',
        'enable_3d_court_world', 'is_analyzed', 'created_at',
    )
    list_filter = ('shot_type', 'dominant_hand', 'enable_3d_court_world', 'is_analyzed', 'created_at')
    search_fields = ('title', 'user__username', 'video_sha256')
    readonly_fields = ('created_at', 'updated_at', 'video_sha256')
    list_select_related = ('user',)
    fieldsets = (
        ('Basic Information', {
            'fields': ('title', 'user', 'video_sha256', 'created_at', 'updated_at'),
        }),
        ('Video Files', {
            'fields': ('input_video', 'output_video'),
        }),
        ('Analysis Configuration', {
            'fields': (
                'shot_type', 'dominant_hand', 'process_interval',
                'source_fps', 'enable_3d_court_world', 'court_region',
            ),
        }),
        ('Analysis Results', {
            'fields': (
                'is_analyzed', 'analysis_summary', 'pre_hit_frame',
                'hit_frame', 'follow_through_frame',
            ),
        }),
    )


@admin.register(AnalysisJob)
class AnalysisJobAdmin(admin.ModelAdmin):
    """Admin interface for DB-persisted AnalysisJob records."""

    list_display = ('id', 'analysis', 'status', 'progress', 'stop_requested', 'updated_at')
    list_filter = ('status', 'stop_requested', 'created_at')
    search_fields = ('analysis__title', 'analysis__user__username', 'message')
    readonly_fields = ('created_at', 'updated_at')
    list_select_related = ('analysis', 'analysis__user')


@admin.register(SiteSecuritySettings)
class SiteSecuritySettingsAdmin(admin.ModelAdmin):
    """Singleton admin screen for site-wide security quotas (hard cap: 100 sign-ups/hour)."""

    list_display = ('max_signups_per_hour', 'signups_last_hour', 'updated_at')
    readonly_fields = ('signups_last_hour', 'updated_at')
    fields = ('max_signups_per_hour', 'signups_last_hour', 'updated_at')

    @admin.display(description='Sign-Ups (Last Hour)')
    def signups_last_hour(self, obj):
        cutoff = timezone.now() - timedelta(hours=1)
        return User.objects.filter(
            date_joined__gte=cutoff,
            is_staff=False,
            is_superuser=False,
        ).count()

    def has_add_permission(self, request):
        return not SiteSecuritySettings.objects.exists()

    def has_delete_permission(self, request, obj=None):
        return False

    def changelist_view(self, request, extra_context=None):
        SiteSecuritySettings.get_solo()
        return super().changelist_view(request, extra_context=extra_context)
