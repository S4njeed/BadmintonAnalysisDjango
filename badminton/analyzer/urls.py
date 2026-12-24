"""URL patterns for the Analyzer app."""

from django.urls import path
from . import views

app_name = 'analyzer'

urlpatterns = [
    # Main pages
    path('', views.home, name='home'),
    path('upload/', views.upload_video, name='upload_video'),
    path('analysis/<int:analysis_id>/', views.analysis_detail, name='analysis_detail'),
    path('history/', views.analysis_history, name='analysis_history'),
    path('progress/', views.progress_dashboard, name='progress_dashboard'),
    path('compare/', views.compare_analyses, name='compare_analyses'),
    # Removed signup URL from here

    # AJAX endpoints
    path('start-analysis/<int:analysis_id>/', views.start_analysis, name='start_analysis'),
    path('analysis-progress/<int:analysis_id>/', views.analysis_progress, name='analysis_progress'),
    path('analysis-feedback/<int:analysis_id>/', views.analysis_feedback, name='analysis_feedback'),
    path('regenerate-feedback/<int:analysis_id>/', views.regenerate_feedback, name='regenerate_feedback'),
    path('stop-analysis/<int:analysis_id>/', views.stop_analysis, name='stop_analysis'),
    path('detect-court/<int:analysis_id>/', views.detect_court, name='detect_court'),
    path('first-frame/<int:analysis_id>/', views.analysis_first_frame, name='analysis_first_frame'),
    path('save-calibration/<int:analysis_id>/', views.save_court_calibration, name='save_court_calibration'),
    
    # Download & Export endpoints
    path('download/<int:analysis_id>/', views.download_analysis, name='download_analysis'),
    path('export-report/<int:analysis_id>/', views.export_report, name='export_report'),

    # Action endpoints
    path('delete/<int:analysis_id>/', views.delete_analysis, name='delete_analysis'),
]
