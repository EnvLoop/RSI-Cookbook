"""Committed TRL state, including data/config provenance and file integrity."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..trainer.config import TrainingConfig
from ..trl import TRL_VERSION
from ..utils.fs import safe_tree
from ..utils.json import read_json

MANIFEST = "envloop-resume.json"
SCHEMA = "envloop.trl-resume/v1"
STATE_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")


def provenance(config: TrainingConfig, train: Any, evaluation: Any, *, vision: bool = False) -> str:
    value = dict(config=asdict(config), train=train, evaluation=evaluation,
                 vision=vision, world_size=1, trl_version=TRL_VERSION)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def inventory(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(safe_tree(root).rglob("*")):
        if path.is_file() and path.name != MANIFEST:
            with path.open("rb") as stream:
                files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def validate_state(root: Path, config: TrainingConfig) -> int:
    safe_tree(root)
    if config.trainer != "trl" or any(not (root / name).is_file() or (root / name).stat().st_size == 0 for name in STATE_FILES):
        raise ValueError("resume requires a complete TRL optimizer, scheduler, RNG and trainer state")
    state = read_json(root / "trainer_state.json")
    step = state.get("global_step") if isinstance(state, dict) else None
    if type(step) is not int or not 0 < step <= config.max_steps:
        raise ValueError("resume state has an invalid optimizer step")
    weights = list(root.glob("*.safetensors"))
    if not weights or any(path.stat().st_size == 0 for path in weights):
        raise ValueError("resume requires complete model or adapter weights")
    if config.dtype == "float16" and not (root / "scaler.pt").is_file():
        raise ValueError("resume requires the mixed precision scaler state")
    return step


def commit(root: Path, config: TrainingConfig, fingerprint: str, runtime: dict[str, str]) -> int:
    step = validate_state(root, config)
    metadata = dict(schema=SCHEMA, step=step, config=asdict(config),
                    provenance=fingerprint, runtime=runtime, files=inventory(root))
    temporary = root / (MANIFEST + ".pending")
    if temporary.exists():
        raise ValueError("Checkpoint commit is already in progress")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / MANIFEST)
    return step


def verify(root: Path, config: TrainingConfig, *, fingerprint: str | None = None,
           runtime: dict[str, str] | None = None) -> int:
    step = validate_state(root, config)
    metadata = read_json(root / MANIFEST)
    if (not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA
            or metadata.get("step") != step
            or metadata.get("config") != json.loads(json.dumps(asdict(config)))
            or metadata.get("files") != inventory(root)):
        raise ValueError("resume checkpoint is uncommitted, incompatible or incomplete")
    if fingerprint is not None and metadata.get("provenance") != fingerprint:
        raise ValueError("resume dataset/config/topology provenance does not match")
    if runtime is not None and metadata.get("runtime") != runtime:
        raise ValueError("resume runtime versions do not match")
    return step
