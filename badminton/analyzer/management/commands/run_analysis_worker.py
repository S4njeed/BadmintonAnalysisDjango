"""
Dedicated background worker that drains DB-persisted queued AnalysisJob rows.

Usage:
    python badminton/manage.py run_analysis_worker
    python badminton/manage.py run_analysis_worker --once
    python badminton/manage.py run_analysis_worker --poll-interval 0.5
"""

import logging
import signal
import time

from django.core.management.base import BaseCommand
from django.db import close_old_connections, connection, transaction
from django.utils import timezone

from analyzer.models import AnalysisJob
from analyzer.services.video_analysis_app import DjangoVideoAnalysisApp

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Process queued AnalysisJob records outside the web server process."

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Process at most one queued job and exit.",
        )
        parser.add_argument(
            "--poll-interval",
            type=float,
            default=1.0,
            help="Seconds to sleep between queue polls when idle (default: 1.0).",
        )

    def _claim_next_job(self):
        close_old_connections()
        if connection.features.has_select_for_update_skip_locked:
            with transaction.atomic():
                candidate = (
                    AnalysisJob.objects.select_for_update(skip_locked=True)
                    .filter(status="queued")
                    .select_related("analysis")
                    .order_by("created_at", "id")
                    .first()
                )
                if candidate is None:
                    return None
                candidate.status = "running"
                candidate.message = "Worker picked up job..."
                candidate.updated_at = timezone.now()
                candidate.save(update_fields=["status", "message", "updated_at"])
                return candidate

        candidate = (
            AnalysisJob.objects.filter(status="queued")
            .select_related("analysis")
            .order_by("created_at", "id")
            .first()
        )
        if candidate is None:
            return None
        updated = AnalysisJob.objects.filter(pk=candidate.pk, status="queued").update(
            status="running",
            message="Worker picked up job...",
            updated_at=timezone.now(),
        )
        if updated != 1:
            return None
        candidate.refresh_from_db()
        return candidate

    def _process_job(self, job: AnalysisJob) -> bool:
        analysis = job.analysis
        self.stdout.write(f"[worker] Starting job #{job.id} (analysis #{analysis.id})")
        analyzer = DjangoVideoAnalysisApp(analysis)

        def _on_progress(prog: int, msg: str) -> None:
            AnalysisJob.objects.filter(pk=job.pk).update(
                status="running",
                progress=max(0, min(100, int(prog))),
                message=str(msg)[:255],
                updated_at=timezone.now(),
            )

        def _check_stop() -> bool:
            return bool(AnalysisJob.objects.filter(pk=job.pk, stop_requested=True).exists())

        analyzer.progress_callback = _on_progress
        analyzer.stop_check_callback = _check_stop

        try:
            result = analyzer.analyze_video(defer_ai_feedback=False)
            if isinstance(result, dict) and result.get("status") == "complete":
                AnalysisJob.objects.filter(pk=job.pk).update(
                    status="completed",
                    progress=100,
                    message="Analysis completed successfully",
                    updated_at=timezone.now(),
                )
                self.stdout.write(self.style.SUCCESS(f"[worker] Completed job #{job.id}"))
                return True
            err_msg = str((result or {}).get("message", "Analysis failed"))[:255]
            AnalysisJob.objects.filter(pk=job.pk).update(
                status="error",
                message=err_msg,
                updated_at=timezone.now(),
            )
            self.stderr.write(f"[worker] Job #{job.id} failed: {err_msg}")
            return False
        except Exception as exc:
            logger.exception("Worker error processing job %s", job.id)
            AnalysisJob.objects.filter(pk=job.pk).update(
                status="error",
                message=str(exc)[:255] or "Worker encountered an internal error.",
                updated_at=timezone.now(),
            )
            self.stderr.write(f"[worker] Job #{job.id} crashed: {exc}")
            return False

    def handle(self, *args, **options):
        once = bool(options["once"])
        poll_interval = max(0.1, float(options["poll_interval"]))
        stop_flag = {"stop": False}

        def _handle_signal(signum, frame):
            stop_flag["stop"] = True
            self.stdout.write("[worker] Shutdown signal received; finishing current job...")

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

        self.stdout.write(f"[worker] Ready (once={once}, poll_interval={poll_interval}s)")
        while not stop_flag["stop"]:
            job = self._claim_next_job()
            if job is not None:
                try:
                    self._process_job(job)
                finally:
                    close_old_connections()
                if once:
                    return
            elif once:
                self.stdout.write("[worker] No queued jobs found.")
                return
            else:
                time.sleep(poll_interval)
