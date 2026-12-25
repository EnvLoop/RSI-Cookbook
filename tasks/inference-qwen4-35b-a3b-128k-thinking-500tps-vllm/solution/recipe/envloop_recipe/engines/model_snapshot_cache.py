"""Reuse complete, pinned Swift model snapshots on a retained worker."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from .model_snapshot import validate_local_snapshot
from .utils.fs import safe_path

CACHE_HOME = "ENVLOOP_SWIFT_MODEL_SNAPSHOT_CACHE"


def _file_digests(model: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(model.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(model).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def cached_snapshot(model_id: str, revision: str, trust_remote_code: bool, download: Callable[[Path], Path]) -> Path:
    import fcntl

    cache = Path(os.environ.get(CACHE_HOME, ""))
    if not cache.is_absolute() or cache.is_symlink():
        raise ValueError("Model snapshot reuse requires a private absolute worker cache directory")
    safe_path(cache.parent, directory=True)
    cache.mkdir(mode=0o700, exist_ok=True)
    root = cache / "envloop-model-snapshots-v1"
    root.mkdir(mode=0o700, exist_ok=True)
    safe_path(root, directory=True)

    identity = json.dumps([model_id, revision, trust_remote_code], separators=(",", ":"))
    key = hashlib.sha256(identity.encode()).hexdigest()
    entry = root / key
    local = entry / "model"
    lock = os.open(root / (key + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock, "rb") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if entry.is_symlink():
            raise ValueError("Invalid model snapshot cache entry")
        if entry.exists():
            receipt = entry / "manifest.json"
            if receipt.is_symlink() or not receipt.is_file():
                raise ValueError("Cached model snapshot has no verified manifest")
            verified = validate_local_snapshot(local)
            expected = {"identity": identity, "files": _file_digests(verified)}
            if json.loads(receipt.read_text()) != expected:
                raise ValueError("Cached model snapshot does not match its recorded contents")
            print("ENVLOOP_MODEL_SNAPSHOT_CACHE hit", flush=True)
            return verified

        with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as temporary:
            staging = Path(temporary)
            download_dir = staging / "download"
            download_dir.mkdir(mode=0o700)
            snapshot = validate_local_snapshot(download(download_dir))
            prepared = staging / "entry"
            prepared.mkdir(mode=0o700)
            manifest = {"identity": identity, "files": _file_digests(snapshot)}
            snapshot.rename(prepared / "model")
            (prepared / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
            prepared.rename(entry)
        print("ENVLOOP_MODEL_SNAPSHOT_CACHE miss", flush=True)
        return local
