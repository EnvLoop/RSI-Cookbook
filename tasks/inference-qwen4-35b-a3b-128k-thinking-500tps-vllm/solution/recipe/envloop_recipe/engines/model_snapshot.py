"""Validate model weights materialized by the platform."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from .utils.fs import safe_tree


def validate_local_snapshot(model: Path) -> Path:
    root = safe_tree(model)
    if not (root / "config.json").is_file() or not any(root.glob("*.safetensors")):
        raise ValueError("Fixed model snapshot has no supported safetensors weights")
    for index in root.glob("*.safetensors.index.json"):
        document = json.loads(index.read_text())
        mapping = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid model safetensors index")
        for shard in mapping.values():
            if (not isinstance(shard, str) or PurePosixPath(shard).name != shard
                    or not shard.endswith(".safetensors") or not (root / shard).is_file()):
                raise ValueError("Model snapshot is missing a safetensors shard")
    return root
