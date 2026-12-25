"""Consume a platform-bound source file without interpreting ANS or credentials."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..model_snapshot import validate_local_snapshot
from ..utils.fs import safe_tree
from ..utils.json import read_json
from .config import TrainingConfig


def model_source(path: Path, config: TrainingConfig) -> dict[str, Any]:
    message = 'Invalid model source proof or materialized model snapshot'
    root = safe_tree(path)
    if (root / 'config.json').is_file() and any(root.glob('*.safetensors')):
        validate_local_snapshot(root)
        return {
            'schema': 'envloop.model-snapshot/v1',
            'model': config.model,
            'revision': config.model_revision,
            'weights_downloaded': True,
        }
    proof = root / 'model-source.json'
    if set(root.iterdir()) != {proof} or not proof.is_file() or proof.stat().st_size > 16384:
        raise ValueError(message)
    value = read_json(proof)
    fields = {'schema', 'uri', 'manifest_sha256', 'model', 'revision', 'weights_downloaded'}
    if (not isinstance(value, dict) or set(value) != fields
            or value['schema'] != 'envloop.model-source/v1' or value['weights_downloaded'] is not False
            or value['model'] != config.model or value['revision'] != config.model_revision
            or not isinstance(value['uri'], str) or not 0 < len(value['uri']) <= 4096
            or not isinstance(value['manifest_sha256'], str)
            or not re.fullmatch('[a-f0-9]{64}', value['manifest_sha256'])):
        raise ValueError(message)
    return value
