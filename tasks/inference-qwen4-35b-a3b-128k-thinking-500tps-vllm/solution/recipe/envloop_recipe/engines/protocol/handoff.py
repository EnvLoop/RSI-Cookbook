"""Only the four public file handoff variables are consumed here."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..checkpoint.validation import validate_checkpoint
from ..trainer.config import (
    TrainingConfig,
    TrainingContext,
    TrainingInputs,
    TrainingResources,
)
from ..trainer.model_source import model_source
from ..utils.checks import positive_integer
from ..utils.fs import safe_tree
from ..utils.json import read_json


def model_read_token(params: Mapping[str, Any]) -> str | None:
    token = params.get("hf_token")
    if token is not None and (not isinstance(token, str) or not token or any(char.isspace() for char in token)):
        raise ValueError("Invalid Hugging Face read token")
    return token


def load_context(environ: Mapping[str, str] | None = None) -> TrainingContext:
    env = os.environ if environ is None else environ
    try:
        job = read_json(env["ENVLOOP_JOB_FILE"])
        params = read_json(env["ENVLOOP_PARAMS_FILE"])
        inputs = read_json(env["ENVLOOP_INPUTS_FILE"])
        output = Path(env["ENVLOOP_OUTPUT_DIR"])
    except KeyError as exc:
        raise ValueError(f"Missing file handoff: {exc.args[0]}") from exc
    if not isinstance(params, dict):
        raise ValueError("Training parameters must be an object")
    hf_token = model_read_token(params)
    operational = {"image", "command", "timeout_seconds", "max_retries", "hf_token", "swift_step_trace", "swift_eval_after_save"}
    config = TrainingConfig.from_mapping(
        {key: value for key, value in params.items() if key not in operational}
    )
    if not isinstance(job, dict) or job.get("type") != "train":
        raise ValueError("Training job handoff required")
    resources = job.get("resources", {})
    if not isinstance(resources, dict) or set(resources) - {
        "gpus",
        "cpus",
        "memory_mb",
        "gpu_type",
        "storage_mb",
        "shm_mb",
    }:
        raise ValueError("Unsupported single-node training resources")
    for key in ("storage_mb", "shm_mb"):
        if key in resources:
            positive_integer(key, resources[key])
    if "gpu_type" in resources and (
        not isinstance(resources["gpu_type"], str) or not resources["gpu_type"]
    ):
        raise ValueError("Invalid gpu_type")
    if not isinstance(inputs, dict) or set(inputs) - {
        "train_dataset",
        "eval_dataset",
        "checkpoint",
        "resume_from_checkpoint",
        "model",
    }:
        raise ValueError("Unsupported training input slot")
    paths: dict[str, Any] = {}
    for name, item in inputs.items():
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError(
                "Input slots require objects with absolute materialized paths"
            )
        paths[name] = safe_tree(item["path"])
    if "train_dataset" not in paths:
        raise ValueError("train_dataset input required")
    materialized = TrainingInputs(**paths)
    if materialized.model is not None:
        proof = model_source(materialized.model, config)
        if not proof.get('weights_downloaded') and any(
            proof[key] != inputs['model'].get(key) for key in ('uri', 'manifest_sha256')
        ):
            raise ValueError('Model source proof does not match the frozen platform input')
    if materialized.checkpoint is not None:
        validate_checkpoint(materialized.checkpoint, config)
    if materialized.resume_from_checkpoint is not None:
        validate_checkpoint(materialized.resume_from_checkpoint, config, resume=True)
    return TrainingContext(
        config,
        materialized,
        output,
        TrainingResources(
            **{
                key: value
                for key, value in resources.items()
                if key in ("gpus", "cpus", "memory_mb")
            }
        ),
        hf_token=hf_token,
        swift_step_trace=params.get("swift_step_trace", False),
        swift_eval_after_save=params.get("swift_eval_after_save", False),
    )


__all__ = ["load_context"]
