"""Management command to deduplicate media files, resize keyframes, and remove orphans."""

import os
import shutil
import tempfile
from pathlib import Path

import cv2
from django.conf import settings
from django.core.management.base import BaseCommand

from analyzer.models import (
    VIDEO_FILE_FIELDS,
    VideoAnalysis,
    _safe_video_ext,
    compute_file_sha256,
)
from analyzer.services.video_analysis_app import (
    _probe_video_codec,
    prepare_playable_output_video,
)

SUBDIRS = ("videos", "outputs", "frames")


def _norm_rel(name: str) -> str:
    return str(name or "").replace("\\", "/").lstrip("/")


def _measure_media(media_root: str) -> dict:
    stats = {}
    total_files = 0
    total_bytes = 0
    for sub in SUBDIRS:
        sub_dir = os.path.join(media_root, sub)
        f_count = 0
        b_total = 0
        if os.path.isdir(sub_dir):
            for root, _, files in os.walk(sub_dir):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    try:
                        b_total += os.path.getsize(fpath)
                        f_count += 1
                    except OSError:
                        pass
        stats[sub] = (f_count, b_total)
        total_files += f_count
        total_bytes += b_total
    stats["total"] = (total_files, total_bytes)
    return stats


def _format_stats(label: str, stats: dict) -> str:
    lines = [f"{label}:"]
    for key in (*SUBDIRS, "total"):
        cnt, nbytes = stats[key]
        lines.append(f"  {key:8s}: {cnt:4d} files, {nbytes / (1024 * 1024):7.2f} MiB")
    return "\n".join(lines)


class Command(BaseCommand):
    help = "Deduplicate VideoAnalysis videos by SHA-256, share canvas output videos, resize keyframes, and purge orphans."

    def add_arguments(self, parser):
        parser.add_argument(
            "--resize-keyframes",
            action="store_true",
            help="Downscale referenced keyframe JPEGs wider than 960px in-place at quality 80.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report actions without modifying DB rows or files.",
        )

    def handle(self, *args, **options):
        resize_keyframes = bool(options["resize_keyframes"])
        dry_run = bool(options["dry_run"])
        media_root = str(settings.MEDIA_ROOT)

        before_stats = _measure_media(media_root)
        self.stdout.write(_format_stats("BEFORE", before_stats))

        canonical_by_sha = {}  # sha -> (rel_name, abs_path, is_h264_yuv420_mp4)
        rows = list(VideoAnalysis.objects.all().order_by("id"))

        # 1. Backfill video_sha256 and deduplicate input_video onto canonical videos/<sha[:16]>.<ext>
        for row in rows:
            if not row.input_video or not row.input_video.name:
                continue
            cur_rel = _norm_rel(row.input_video.name)
            cur_abs = os.path.join(media_root, cur_rel.replace("/", os.sep))
            if not os.path.isfile(cur_abs):
                self.stdout.write(self.style.WARNING(f"  [row #{row.id}] Missing input_video on disk: {cur_rel}"))
                continue

            sha = (row.video_sha256 or "").strip().lower()
            if len(sha) != 64:
                sha = compute_file_sha256(cur_abs)

            if sha not in canonical_by_sha:
                ext = _safe_video_ext(cur_abs)
                codec, pix_fmt = _probe_video_codec(cur_abs)
                is_h264_fast = codec == "h264" and pix_fmt in ("yuv420p", "yuvj420p")
                can_ext = "mp4" if is_h264_fast else ext
                can_rel = f"videos/{sha[:16]}.{can_ext}"
                can_abs = os.path.join(media_root, "videos", f"{sha[:16]}.{can_ext}")

                if not dry_run and not os.path.isfile(can_abs):
                    os.makedirs(os.path.dirname(can_abs), exist_ok=True)
                    fd, tmp_path = tempfile.mkstemp(prefix=f"canon_{sha[:8]}_", suffix=f".{can_ext}", dir=os.path.dirname(can_abs))
                    os.close(fd)
                    try:
                        if is_h264_fast:
                            prepare_playable_output_video(cur_abs, tmp_path, 30.0)
                        else:
                            shutil.copy2(cur_abs, tmp_path)
                        os.replace(tmp_path, can_abs)
                    finally:
                        if os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
                canonical_by_sha[sha] = (can_rel, can_abs, is_h264_fast)

            can_rel, can_abs, is_h264_fast = canonical_by_sha[sha]
            update_fields = []
            if row.video_sha256 != sha:
                row.video_sha256 = sha
                update_fields.append("video_sha256")
            if cur_rel != can_rel:
                self.stdout.write(f"  [row #{row.id}] input_video: {cur_rel} -> {can_rel}")
                row.input_video.name = can_rel
                update_fields.append("input_video")

            # 2. Canvas-overlay analyses (overlay_telemetry present) can safely reuse canonical H.264 input MP4
            summary = row.analysis_summary if isinstance(row.analysis_summary, dict) else {}
            overlay = summary.get("overlay_telemetry")
            has_canvas_overlay = isinstance(overlay, dict) and bool(overlay.get("frames"))
            if has_canvas_overlay and is_h264_fast:
                out_rel = _norm_rel(row.output_video.name) if row.output_video and row.output_video.name else ""
                if out_rel != can_rel:
                    self.stdout.write(f"  [row #{row.id}] output_video (canvas reuse): {out_rel or '(empty)'} -> {can_rel}")
                    row.output_video.name = can_rel
                    update_fields.append("output_video")

            if update_fields and not dry_run:
                row.save(update_fields=update_fields)

        # 3. Collect all referenced relative paths across all 5 file fields
        referenced = set()
        for row in rows:
            for field_name in VIDEO_FILE_FIELDS:
                ff = getattr(row, field_name, None)
                if ff and getattr(ff, "name", None):
                    referenced.add(_norm_rel(ff.name))
        # Ensure canonical paths are preserved even during --dry-run
        for can_rel, _, _ in canonical_by_sha.values():
            referenced.add(_norm_rel(can_rel))

        # 4. Resize referenced keyframes > 960px wide
        resized_count = 0
        bytes_saved_frames = 0
        if resize_keyframes:
            keyframe_rels = set()
            for row in rows:
                for kf_field in ("pre_hit_frame", "hit_frame", "follow_through_frame"):
                    ff = getattr(row, kf_field, None)
                    if ff and getattr(ff, "name", None):
                        keyframe_rels.add(_norm_rel(ff.name))

            for rel in sorted(keyframe_rels):
                abs_path = os.path.join(media_root, rel.replace("/", os.sep))
                if not os.path.isfile(abs_path):
                    continue
                img = cv2.imread(abs_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                if w <= 960:
                    continue
                old_size = os.path.getsize(abs_path)
                scale = 960.0 / float(w)
                new_h = max(1, int(round(h * scale)))
                resized = cv2.resize(img, (960, new_h), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    continue
                new_bytes = buf.tobytes()
                if not dry_run:
                    fd, tmp_path = tempfile.mkstemp(prefix="kf_", suffix=".jpg", dir=os.path.dirname(abs_path))
                    os.close(fd)
                    try:
                        with open(tmp_path, "wb") as f:
                            f.write(new_bytes)
                        os.replace(tmp_path, abs_path)
                    finally:
                        if os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
                resized_count += 1
                bytes_saved_frames += max(0, old_size - len(new_bytes))

            self.stdout.write(
                f"  Keyframes resized (>960px -> 960px q=80): {resized_count} files "
                f"({bytes_saved_frames / (1024 * 1024):.2f} MiB saved)"
            )

        # 5. Delete orphaned files in media/videos, media/outputs, media/frames
        orphans_removed = 0
        orphan_bytes = 0
        media_path = Path(media_root)
        for sub in SUBDIRS:
            sub_path = media_path / sub
            if not sub_path.is_dir():
                continue
            for fpath in sorted(sub_path.rglob("*")):
                if not fpath.is_file():
                    continue
                rel = _norm_rel(str(fpath.relative_to(media_path)))
                if rel not in referenced:
                    fsize = fpath.stat().st_size
                    orphans_removed += 1
                    orphan_bytes += fsize
                    if not dry_run:
                        fpath.unlink()

        self.stdout.write(
            f"  Orphans {'would be ' if dry_run else ''}removed: {orphans_removed} files "
            f"({orphan_bytes / (1024 * 1024):.2f} MiB)"
        )

        if not dry_run:
            after_stats = _measure_media(media_root)
            self.stdout.write(_format_stats("AFTER", after_stats))
            freed = before_stats["total"][1] - after_stats["total"][1]
            self.stdout.write(
                self.style.SUCCESS(
                    f"Total space freed: {freed / (1024 * 1024):.2f} MiB "
                    f"({before_stats['total'][0] - after_stats['total'][0]} files removed)"
                )
            )
