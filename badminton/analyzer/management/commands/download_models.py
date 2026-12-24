"""
Management command to verify or download required ML weights into badminton/models/
and badminton/llm/models/ with SHA-256 checksum verification.

Usage:
    python manage.py download_models --check
    python manage.py download_models --dry-run
    python manage.py download_models
    python manage.py download_models --group pose --include-optional
    python manage.py download_models --only rf-detr-nano.pth
"""

import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


@dataclass(frozen=True)
class ModelSpec:
    name: str
    rel_path: str  # Relative to settings.BASE_DIR (badminton/)
    group: str  # 'pose', 'detector', 'shuttle', 'llm'
    sha256: str
    size_bytes: int
    license: str
    url: Optional[str] = None
    optional: bool = False
    custom_note: str = ""
    downloader: Optional[str] = None  # Special handler key


MODEL_MANIFEST: List[ModelSpec] = [
    ModelSpec(
        name="instanthmr-small-fit1.onnx",
        rel_path="models/instanthmr/instanthmr-small-fit1.onnx",
        group="pose",
        sha256="087be315a149a81684d29ac74f62e7b1d695feb705e6a42b33c396200a88a366",
        size_bytes=67635247,
        license="InstantHMR",
        url="https://huggingface.co/momolesang/InstantHMR/resolve/main/instanthmr-small-fit1.onnx",
    ),
    ModelSpec(
        name="mhr-body.onnx",
        rel_path="models/instanthmr/mhr-body.onnx",
        group="pose",
        sha256="eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb",
        size_bytes=12676712,
        license="InstantHMR",
        url="https://huggingface.co/momolesang/InstantHMR/resolve/main/mhr-body.onnx",
    ),
    ModelSpec(
        name="instanthmr-medium-fit2.onnx",
        rel_path="models/instanthmr/instanthmr-medium-fit2.onnx",
        group="pose",
        sha256="47bc5b64616bb5993f579be6f92a8ed37b79ee0b0dcf4848d4922f4be43d33f3",
        size_bytes=83250873,
        license="InstantHMR",
        url="https://huggingface.co/momolesang/InstantHMR/resolve/main/instanthmr-medium-fit2.onnx",
        optional=True,
    ),
    ModelSpec(
        name="rf-detr-nano.pth",
        rel_path="models/rf-detr-nano.pth",
        group="detector",
        sha256="d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",
        size_bytes=366287238,
        license="Apache-2.0",
        downloader="rfdetr_nano",
    ),
    ModelSpec(
        name="TrackNetBeta.pt",
        rel_path="models/TrackNetBeta.pt",
        group="shuttle",
        sha256="9f8ba48dccfbabb36599c9ee22972a099a4d89c7a408ea54f6a9428841b8af2a",
        size_bytes=69503951,
        license="Custom trained",
        custom_note=(
            "Custom multi-environment checkpoint. Train locally with: "
            "python badminton/training/prepare_datasets.py && python badminton/training/train_tracknetv6.py"
        ),
    ),
    ModelSpec(
        name="rfdetr-nano-shuttlecock.pth",
        rel_path="models/rfdetr-nano-shuttlecock.pth",
        group="shuttle",
        sha256="f5fa655c1ae999a4059b58794371cbae6349cff8ded87ec3afaef869ca21f396",
        size_bytes=122475454,
        license="Apache-2.0 (custom fine-tuned)",
        custom_note=(
            "Custom fine-tuned 640px shuttlecock fallback checkpoint. Train locally with: "
            "python badminton/training/prepare_datasets.py && python badminton/training/train_rfdetr_shuttle.py"
        ),
    ),
    ModelSpec(
        name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
        rel_path="llm/models/Qwen3.5-4B-UD-Q4_K_XL.gguf",
        group="llm",
        sha256="b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7",
        size_bytes=2912109728,
        license="Qwen3.5 (GGUF)",
        url="https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-UD-Q4_K_XL.gguf",
    ),
    ModelSpec(
        name="mmproj-BF16.gguf",
        rel_path="llm/models/mmproj-BF16.gguf",
        group="llm",
        sha256="302b92d565080b9cc0281186979ae75a7429ec23d14f6f7607a035539b21f3a6",
        size_bytes=675569344,
        license="Qwen3.5 (GGUF)",
        url="https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-BF16.gguf",
    ),
]


def compute_sha256(path: str, chunk_size: int = 4 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def download_file_atomic(
    url: str,
    dest_path: str,
    expected_sha256: Optional[str] = None,
    timeout: int = 60,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Stream-download a URL to `<dest_path>.part`, verify SHA-256 if given, then atomically replace."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    part_path = f"{dest_path}.part"
    hasher = hashlib.sha256()
    downloaded = 0
    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0)
            with open(part_path, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    out.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)
        digest = hasher.hexdigest().lower()
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")
        os.replace(part_path, dest_path)
        return digest
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


class Command(BaseCommand):
    help = "Verify or download required ML/LLM model weights with SHA-256 verification."

    def add_arguments(self, parser):
        parser.add_argument(
            "--check",
            action="store_true",
            help="Check presence and SHA-256 checksums of local weights without downloading.",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="With --check, exit with a non-zero status if any selected model is missing or invalid.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Print actions that would be performed without writing or downloading files.",
        )
        parser.add_argument(
            "--group",
            choices=["all", "pose", "detector", "shuttle", "llm"],
            default="all",
            help="Restrict operation to a specific model group.",
        )
        parser.add_argument(
            "--only",
            default="",
            help="Target a single model by exact filename from the manifest.",
        )
        parser.add_argument(
            "--include-optional",
            action="store_true",
            help="Include optional checkpoints (e.g. instanthmr-medium-fit2.onnx).",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Re-download even when the local file exists and matches its SHA-256 checksum.",
        )
        parser.add_argument(
            "--skip-verify",
            action="store_true",
            help="Skip SHA-256 verification for existing files (presence check only).",
        )

    def _select_specs(self, options: Dict) -> List[ModelSpec]:
        only = (options.get("only") or "").strip()
        group = options.get("group") or "all"
        include_opt = bool(options.get("include_optional"))

        if only:
            matches = [s for s in MODEL_MANIFEST if s.name == only]
            if not matches:
                valid = ", ".join(s.name for s in MODEL_MANIFEST)
                raise CommandError(f"Unknown model '{only}'. Available: {valid}")
            return matches

        selected = []
        for spec in MODEL_MANIFEST:
            if group != "all" and spec.group != group:
                continue
            if spec.optional and not include_opt:
                continue
            selected.append(spec)
        return selected

    def handle(self, *args, **options):
        specs = self._select_specs(options)
        check_only = bool(options["check"])
        strict = bool(options["strict"])
        dry_run = bool(options["dry_run"])
        force = bool(options["force"])
        skip_verify = bool(options["skip_verify"])

        base_dir = str(settings.BASE_DIR)
        issues = 0
        downloaded = 0

        for spec in specs:
            dest_path = os.path.join(base_dir, spec.rel_path)
            exists = os.path.isfile(dest_path)
            opt_tag = " [optional]" if spec.optional else ""
            header = f"[{spec.group}] {spec.name} ({_fmt_mb(spec.size_bytes)}, {spec.license}){opt_tag}"

            if exists and not force:
                if skip_verify:
                    self.stdout.write(self.style.SUCCESS(f"OK (present): {header}"))
                    continue
                actual = compute_sha256(dest_path)
                if actual == spec.sha256.lower():
                    self.stdout.write(self.style.SUCCESS(f"OK (sha256 verified): {header}"))
                    continue
                self.stdout.write(
                    self.style.ERROR(
                        f"MISMATCH: {header} -> expected {spec.sha256[:12]}..., got {actual[:12]}..."
                    )
                )
                if check_only or dry_run:
                    issues += 1
                    continue

            if not exists and check_only:
                self.stdout.write(self.style.WARNING(f"MISSING: {header} -> {dest_path}"))
                if spec.custom_note:
                    self.stdout.write(f"  Note: {spec.custom_note}")
                issues += 1
                continue

            if dry_run:
                if spec.url or spec.downloader:
                    src = spec.url or f"handler:{spec.downloader}"
                    self.stdout.write(f"WOULD DOWNLOAD: {header} <- {src}")
                else:
                    self.stdout.write(f"CUSTOM WEIGHT: {header} -> {spec.custom_note}")
                continue

            if spec.downloader == "rfdetr_nano":
                self.stdout.write(f"Downloading {header} via rfdetr asset helper...")
                from analyzer.services.rfdetr_service import ensure_rfdetr_nano_weights

                path = ensure_rfdetr_nano_weights(dest_path)
                if not skip_verify:
                    actual = compute_sha256(path)
                    if actual != spec.sha256.lower():
                        raise CommandError(
                            f"SHA-256 mismatch for {spec.name}: expected {spec.sha256}, got {actual}"
                        )
                self.stdout.write(self.style.SUCCESS(f"DOWNLOADED: {header}"))
                downloaded += 1
                continue

            if not spec.url:
                self.stdout.write(self.style.WARNING(f"MANUAL/TRAIN REQUIRED: {header}"))
                if spec.custom_note:
                    self.stdout.write(f"  {spec.custom_note}")
                issues += 1
                continue

            self.stdout.write(f"Downloading {header}...")
            last_pct = {"val": -1}

            def _progress(done: int, total: int):
                if total > 0:
                    pct = int((done * 100) / total)
                    if pct >= last_pct["val"] + 20 or pct == 100:
                        last_pct["val"] = pct
                        self.stdout.write(f"  ... {pct}% ({_fmt_mb(done)} / {_fmt_mb(total)})")
                        sys.stdout.flush()

            try:
                download_file_atomic(
                    spec.url,
                    dest_path,
                    expected_sha256=None if skip_verify else spec.sha256,
                    progress_cb=_progress,
                )
            except Exception as exc:
                raise CommandError(f"Failed downloading {spec.name}: {exc}") from exc

            self.stdout.write(self.style.SUCCESS(f"DOWNLOADED & VERIFIED: {header}"))
            downloaded += 1

        self.stdout.write(
            f"Summary: checked={len(specs)}, downloaded={downloaded}, issues={issues}"
        )
        if check_only and strict and issues > 0:
            raise CommandError(f"{issues} model weight issue(s) detected.")
