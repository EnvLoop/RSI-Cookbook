"""Dataset export transfer engine: SHA-256 verification, resume, overwrite guard, atomic manifest."""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .provider import ExportError, ExportProvider

EXPORT_MANIFEST_SCHEMA = "envloop.dataset-export-manifest/v1"
EXPORT_MANIFEST_FILENAME = "export-manifest.json"
EXPORT_ARCHIVE_FILENAME = "bundle.tar.gz"
EXPORT_RECEIPT_SCHEMA = "envloop.dataset-export-receipt/v1"
DEFAULT_ARCHIVE_MAX_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB


def validate_relative_path(path: str) -> str:
    if not path or len(path) > 1024 or path.startswith("/") or "\\" in path:
        raise ExportError("INVALID_EXPORT_PATH", f"Unsafe relative path: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts) or str(PurePosixPath(path)) != path:
        raise ExportError("INVALID_EXPORT_PATH", f"Unsafe relative path: {path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ExportError("INVALID_EXPORT_PATH", "Relative path contains control characters.")
    if path == EXPORT_MANIFEST_FILENAME:
        raise ExportError("INVALID_EXPORT_PATH", f"Reserved file name '{EXPORT_MANIFEST_FILENAME}' cannot be a source file.")
    return path


def normalize_target_prefix(prefix: str, dataset_name: str, dataset_version: str) -> str:
    segments: list[str] = []
    for raw in (prefix, dataset_name, dataset_version):
        cleaned = raw.strip("/")
        if not cleaned:
            continue
        for seg in cleaned.split("/"):
            if seg in ("", ".", "..") or "\\" in seg or any(ord(ch) < 32 or ord(ch) == 127 for ch in seg):
                raise ExportError("INVALID_EXPORT_PREFIX", "Invalid target prefix segment.")
            segments.append(seg)
    if not segments:
        raise ExportError("INVALID_EXPORT_PREFIX", "Target prefix cannot be empty.")
    return "/".join(segments)


@dataclass(frozen=True)
class SourceFile:
    relative_path: str
    size_bytes: int
    sha256: str
    open_stream: Callable[[], BinaryIO]
    content_type: str = "application/octet-stream"


@dataclass(frozen=True)
class ExportPlan:
    export_id: str
    dataset_uri: str
    dataset_name: str
    dataset_version: str
    dataset_type: str
    manifest_sha256: str
    dataset_status: str
    target_prefix: str
    overwrite: bool
    files: Sequence[SourceFile]
    files_subdir: str = ""
    create_archive: bool = False
    archive_max_bytes: int = DEFAULT_ARCHIVE_MAX_BYTES
    write_only: bool = False


@dataclass(frozen=True)
class ExportReceipt:
    export_id: str
    dataset_uri: str
    manifest_sha256: str
    dataset_status: str
    provider: str
    target_prefix: str
    total_files_count: int
    uploaded_files_count: int
    skipped_files_count: int
    total_bytes: int
    transferred_bytes: int
    export_manifest_key: str
    export_manifest_sha256: str
    exported_at: str
    elapsed_seconds: float
    files_prefix: str = ""
    archive_key: str | None = None
    archive_size_bytes: int | None = None
    archive_sha256: str | None = None
    archive_skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": EXPORT_RECEIPT_SCHEMA,
            "export_id": self.export_id,
            "dataset_uri": self.dataset_uri,
            "manifest_sha256": self.manifest_sha256,
            "dataset_status": self.dataset_status,
            "provider": self.provider,
            "target_prefix": self.target_prefix,
            "files_prefix": self.files_prefix or self.target_prefix,
            "total_files_count": self.total_files_count,
            "uploaded_files_count": self.uploaded_files_count,
            "skipped_files_count": self.skipped_files_count,
            "total_bytes": self.total_bytes,
            "transferred_bytes": self.transferred_bytes,
            "export_manifest_key": self.export_manifest_key,
            "export_manifest_sha256": self.export_manifest_sha256,
            "exported_at": self.exported_at,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }
        if self.archive_key is not None:
            payload["archive_key"] = self.archive_key
            payload["archive_size_bytes"] = self.archive_size_bytes
            payload["archive_sha256"] = self.archive_sha256
        if self.archive_skipped_reason is not None:
            payload["archive_skipped_reason"] = self.archive_skipped_reason
        return payload


def _build_bundle_archive(files: Sequence[SourceFile], archive_path: Path) -> tuple[int, str]:
    """Build a deterministic gzip-compressed tar archive of sorted source files."""
    with tarfile.open(archive_path, mode="w:gz", compresslevel=6) as tar:
        for item in sorted(files, key=lambda entry: entry.relative_path):
            info = tarfile.TarInfo(name=item.relative_path)
            info.size = item.size_bytes
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with item.open_stream() as stream:
                tar.addfile(info, fileobj=stream)

    hasher = hashlib.sha256()
    size_bytes = 0
    with archive_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
            size_bytes += len(chunk)
    return size_bytes, hasher.hexdigest()


def execute_export(
    provider: ExportProvider,
    plan: ExportPlan,
    *,
    concurrency: int = 4,
) -> ExportReceipt:
    """Export all frozen dataset files with SHA-256 verification and atomic manifest marker."""
    started = time.monotonic()
    target_prefix = plan.target_prefix.strip("/")
    if not target_prefix:
        raise ExportError("INVALID_EXPORT_PREFIX", "Target prefix is required.")

    files_subdir = plan.files_subdir.strip("/")
    if files_subdir:
        validate_relative_path(files_subdir)
    files_prefix = f"{target_prefix}/{files_subdir}" if files_subdir else target_prefix

    seen_paths: set[str] = set()
    validated_files: list[SourceFile] = []
    for item in plan.files:
        clean_path = validate_relative_path(item.relative_path)
        if not files_subdir and plan.create_archive and clean_path == EXPORT_ARCHIVE_FILENAME:
            raise ExportError(
                "INVALID_EXPORT_PATH",
                f"Reserved archive name '{EXPORT_ARCHIVE_FILENAME}' cannot collide with a source file.",
            )
        if clean_path in seen_paths:
            raise ExportError("INVALID_EXPORT_PATH", f"Duplicate source file path: {clean_path}")
        seen_paths.add(clean_path)
        validated_files.append(item)

    manifest_key = f"{target_prefix}/{EXPORT_MANIFEST_FILENAME}"
    if not plan.overwrite and not plan.write_only:
        existing_manifest = provider.head_object(manifest_key)
        if existing_manifest is not None:
            raise ExportError(
                "EXPORT_ALREADY_EXISTS",
                "Destination already contains a completed export for this dataset version; set overwrite=true to replace.",
            )

    def _export_one(item: SourceFile) -> tuple[bool, int]:
        target_key = f"{files_prefix}/{item.relative_path}"
        if not plan.overwrite and not plan.write_only:
            existing = provider.head_object(target_key)
            if existing is not None and existing.size_bytes == item.size_bytes and existing.sha256 == item.sha256:
                return False, 0
        with item.open_stream() as stream:
            provider.put_stream(
                target_key,
                stream,
                size_bytes=item.size_bytes,
                sha256=item.sha256,
                content_type=item.content_type,
            )
        return True, item.size_bytes

    uploaded_count = 0
    skipped_count = 0
    transferred_bytes = 0
    workers = max(1, min(concurrency, 16))

    if workers == 1 or len(validated_files) <= 1:
        for item in validated_files:
            uploaded, count_bytes = _export_one(item)
            if uploaded:
                uploaded_count += 1
                transferred_bytes += count_bytes
            else:
                skipped_count += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_export_one, item) for item in validated_files]
            for fut in concurrent.futures.as_completed(futures):
                uploaded, count_bytes = fut.result()
                if uploaded:
                    uploaded_count += 1
                    transferred_bytes += count_bytes
                else:
                    skipped_count += 1

    total_bytes = sum(item.size_bytes for item in validated_files)
    archive_key: str | None = None
    archive_size_bytes: int | None = None
    archive_sha256: str | None = None
    archive_skipped_reason: str | None = None

    if plan.create_archive:
        if plan.archive_max_bytes > 0 and total_bytes > plan.archive_max_bytes:
            archive_skipped_reason = "exceeds_archive_max_bytes"
        else:
            archive_key = f"{target_prefix}/{EXPORT_ARCHIVE_FILENAME}"
            with tempfile.TemporaryDirectory(prefix="envloop-export-archive-") as tmp_dir:
                archive_path = Path(tmp_dir) / EXPORT_ARCHIVE_FILENAME
                archive_size_bytes, archive_sha256 = _build_bundle_archive(validated_files, archive_path)
                with archive_path.open("rb") as archive_stream:
                    provider.put_stream(
                        archive_key,
                        archive_stream,
                        size_bytes=archive_size_bytes,
                        sha256=archive_sha256,
                        content_type="application/gzip",
                    )
                transferred_bytes += archive_size_bytes

    exported_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_doc: dict[str, Any] = {
        "schema": EXPORT_MANIFEST_SCHEMA,
        "export_id": plan.export_id,
        "exported_at": exported_at,
        "dataset_uri": plan.dataset_uri,
        "dataset_type": plan.dataset_type,
        "manifest_sha256": plan.manifest_sha256,
        "dataset_status": plan.dataset_status,
        "files_prefix": files_prefix,
        "files": [
            {
                "path": item.relative_path,
                "key": f"{files_prefix}/{item.relative_path}",
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in sorted(validated_files, key=lambda entry: entry.relative_path)
        ],
    }
    if archive_key is not None and archive_size_bytes is not None and archive_sha256 is not None:
        manifest_doc["archive"] = {
            "path": EXPORT_ARCHIVE_FILENAME,
            "key": archive_key,
            "size_bytes": archive_size_bytes,
            "sha256": archive_sha256,
            "content_type": "application/gzip",
        }
    elif archive_skipped_reason is not None:
        manifest_doc["archive_skipped_reason"] = archive_skipped_reason

    manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    provider.put_bytes(
        manifest_key,
        manifest_bytes,
        content_type="application/json",
        sha256=manifest_sha256,
    )

    return ExportReceipt(
        export_id=plan.export_id,
        dataset_uri=plan.dataset_uri,
        manifest_sha256=plan.manifest_sha256,
        dataset_status=plan.dataset_status,
        provider=provider.provider_id,
        target_prefix=target_prefix,
        total_files_count=len(validated_files),
        uploaded_files_count=uploaded_count,
        skipped_files_count=skipped_count,
        total_bytes=total_bytes,
        transferred_bytes=transferred_bytes,
        export_manifest_key=manifest_key,
        export_manifest_sha256=manifest_sha256,
        exported_at=exported_at,
        elapsed_seconds=time.monotonic() - started,
        files_prefix=files_prefix,
        archive_key=archive_key,
        archive_size_bytes=archive_size_bytes,
        archive_sha256=archive_sha256,
        archive_skipped_reason=archive_skipped_reason,
    )
