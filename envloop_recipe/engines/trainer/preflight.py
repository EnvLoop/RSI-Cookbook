"""Install-free request validation, shared by the launcher and the trainer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..checkpoint.validation import validate_checkpoint
from ..data.records import input_file, read_records
from ..trl.data import read_single_token_rows
from .config import TrainingConfig, TrainingContext, TrainingInputs, global_batch_size
from .model_source import model_source


@dataclass(frozen=True)
class Request:
    """Validated records and the optional starting adapter of one training run."""

    train: list[dict[str, Any]]
    evaluation: list[dict[str, Any]] | None
    adapter: Path | None


def preflight(context: TrainingContext) -> Request:
    """Reject before any installation, model download or native process."""
    config, inputs, resources = context.config, context.inputs, context.resources
    if context.output_dir.exists() and any(context.output_dir.iterdir()):
        raise ValueError("Native execution requires a fresh output directory")
    if resources.gpus != 1:
        raise ValueError("UNSUPPORTED_CAPABILITY: TRL execution requires a single GPU")
    if config.method == "grpo" and global_batch_size(config, resources) % 2:
        raise ValueError("GRPO effective batch must be divisible by num_generations=2")
    adapter = validate_request(config, inputs)

    def load(directory: Path) -> list[dict[str, Any]]:
        path = input_file(directory)
        if config.single_token_template is not None:
            return read_single_token_rows(path, config.single_token_template)
        records = read_records(path)
        validate_records(records)
        return records

    train = load(inputs.train_dataset)
    evaluation = load(inputs.eval_dataset) if inputs.eval_dataset else None
    if len(train) < global_batch_size(config, resources):
        raise ValueError("Training data must contain a complete global batch")
    return Request(train, evaluation, adapter)


def validate_request(config: TrainingConfig, inputs: TrainingInputs) -> Path | None:
    if config.lora_rank and not float(config.lora_alpha).is_integer():
        raise ValueError("UNSUPPORTED_CAPABILITY: LoRA alpha must be an integer")
    if config.max_length < 2:
        raise ValueError("max_length must allow both prompt and response")
    if inputs.resume_from_checkpoint is not None:
        validate_checkpoint(inputs.resume_from_checkpoint, config, resume=True)
    if inputs.model is not None:
        model_source(inputs.model, config)
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", config.model
    ):
        raise ValueError(
            "Expected a public Hugging Face repository id with full revision"
        )
    if config.method != "sft" and config.dtype == "float32":
        raise ValueError(
            "UNSUPPORTED_CAPABILITY: RL rollout dtype float32 is not verified; use bfloat16"
        )
    return (
        validate_checkpoint(inputs.checkpoint, config).path
        if inputs.checkpoint is not None
        else None
    )


def validate_records(records: list[dict[str, Any]]) -> None:
    """Closed annotation contract; annotations stay in the source Dataset."""
    annotations = {"id", "ability", "language"}
    for row in records:
        if "messages" not in row or set(row) - {"messages"} - annotations:
            raise ValueError(
                "UNSUPPORTED_CAPABILITY: native text training record fields allow "
                "only messages and optional id, ability, language annotations"
            )
        if any(not isinstance(row[key], str) for key in annotations if key in row):
            raise ValueError(
                "UNSUPPORTED_CAPABILITY: id, ability, language annotations must be strings"
            )
