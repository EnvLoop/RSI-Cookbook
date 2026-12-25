"""Local-tree IO that never follows links in materialized inputs."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def safe_path(path: str | Path, *, directory: bool = False) -> Path:
    value = Path(path)
    if not value.is_absolute() or ".." in value.parts:
        raise ValueError("An absolute contained path is required")
    # Check every lexical ancestor before resolving: even internal links are disallowed.
    for member in (*reversed(value.parents), value):
        if member.is_symlink():
            raise ValueError("Unsafe symbolic link")
    metadata = value.stat()
    mode = metadata.st_mode
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise ValueError(
            "Expected a regular directory" if directory else "Expected a regular file"
        )
    if stat.S_ISREG(mode) and metadata.st_nlink > 1:
        raise ValueError("Unsafe hardlinked regular file")
    return value


def safe_tree(path: str | Path) -> Path:
    root = safe_path(path, directory=True)
    for current, directories, files in os.walk(root, followlinks=False):
        for name in directories:
            safe_path(Path(current) / name, directory=True)
        for name in files:
            safe_path(Path(current) / name)
    return root
