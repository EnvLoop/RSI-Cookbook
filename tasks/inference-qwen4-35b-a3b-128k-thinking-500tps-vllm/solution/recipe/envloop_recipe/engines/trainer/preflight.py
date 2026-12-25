"""Install-free request validation, shared by the launcher and the trainer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..checkpoint.resume import provenance, verify
from ..checkpoint.validation import validate_checkpoint
from ..data.records import input_file, read_agent_records, read_records
from ..data.vision import read_records as read_vision_records
from ..swift.qwen_tool_sft import native_trace_split
from ..swift.traces import read_traces
from ..trl.data import read_single_token_rows
from ..utils.json import parse_json
from .config import TrainingConfig, TrainingContext, TrainingInputs, global_batch_size
from .model_source import model_source


@dataclass(frozen=True)
class Request:
    """Validated records and the optional starting adapter of one training run."""

    train: list[dict[str, Any]]
    evaluation: list[dict[str, Any]] | None
    adapter: Path | None
    vision: bool = False
    trace_images: dict[str, str] | None = None
    trace_bundles: dict[str, str] | None = None


def preflight(context: TrainingContext) -> Request:
    """Reject before any installation, model download or native process."""
    config, inputs, resources = context.config, context.inputs, context.resources
    if context.output_dir.exists() and any(context.output_dir.iterdir()):
        raise ValueError("Native execution requires a fresh output directory")
    qwen4 = config.trainer == "swift" and config.swift_model_type == "qwen4_moe"
    swift_multi_gpu = config.trainer == "swift" and (
        config.swift_tool_traces or qwen4 or not config.lora_rank or config.swift_template == "qwen3_8"
    )
    if qwen4 and resources.gpus < 2:
        raise ValueError("UNSUPPORTED_CAPABILITY: Qwen4 LoRA requires single-node FSDP2 with at least two GPUs")
    if resources.gpus != 1 and not swift_multi_gpu:
        raise ValueError("UNSUPPORTED_CAPABILITY: training execution requires a single GPU")
    if config.swift_eval_steps and inputs.eval_dataset is None:
        raise ValueError("swift_eval_steps requires an eval_dataset")
    if context.swift_eval_after_save and inputs.eval_dataset is None:
        raise ValueError("swift_eval_after_save requires an eval_dataset")
    if config.trainer == "swift" and (
        inputs.checkpoint is not None or inputs.resume_from_checkpoint is not None
    ):
        raise ValueError("UNSUPPORTED_CAPABILITY: Swift requires a fresh adapter")
    if config.method == "grpo" and global_batch_size(config, resources) % 2:
        raise ValueError("GRPO effective batch must be divisible by num_generations=2")
    adapter = validate_request(config, inputs)

    train_file = input_file(inputs.train_dataset)
    needs_native_bundle = context.swift_eval_after_save or (
        context.swift_step_trace and config.swift_template == "qwen3_8"
    )
    if needs_native_bundle and not (
        any(train_file.parent.glob("*.tar")) and native_trace_split(train_file)
    ):
        raise ValueError("Swift timing and final evaluation require a native Qwen3.8 image bundle")
    if config.swift_tool_traces:
        eval_file = input_file(inputs.eval_dataset) if inputs.eval_dataset else None
        if context.swift_eval_after_save and eval_file == train_file:
            raise ValueError("Final Swift evaluation requires a separate validation split")
        if any(train_file.parent.glob("*.tar")) or native_trace_split(train_file):
            if config.swift_template != "qwen3_8" or (eval_file is not None and not native_trace_split(eval_file)):
                raise ValueError("Native tool traces require matching Qwen3.8 Dataset splits")
            bundles = {"train": str(train_file)}
            if eval_file is not None:
                bundles["eval"] = str(eval_file)
            return Request([], None, adapter, trace_bundles=bundles)
        train, trace_images = read_traces(train_file)
        evaluation = None
        if eval_file is not None:
            evaluation, eval_images = read_traces(eval_file)
            trace_images.update(eval_images)
        if len(train) < global_batch_size(config, resources):
            raise ValueError("Training data must contain a complete global batch")
        return Request(train, evaluation, adapter, trace_images=trace_images)
    with train_file.open(encoding="utf-8") as stream:
        first = next((parse_json(line) for line in stream if line.strip()), None)
    vision = isinstance(first, dict) and bool({"image_base64", "images"} & first.keys())
    if vision and (
        config.method != "sft" or config.single_token_template is not None
        or (config.enable_thinking is not None and not qwen4)
    ):
        raise ValueError("Image-text datasets require SFT without text template overrides")

    def load(path: Path) -> list[dict[str, Any]]:
        if config.single_token_template is not None:
            return read_single_token_rows(path, config.single_token_template)
        if vision:
            return [dict(row) for row in read_vision_records(path)]
        if config.trainer == "swift" and config.loss_scope == "all_assistant":
            return read_agent_records(path)
        records = read_records(path)
        validate_records(records)
        return records

    train = load(train_file)
    evaluation = load(input_file(inputs.eval_dataset)) if inputs.eval_dataset else None
    if len(train) < global_batch_size(config, resources):
        raise ValueError("Training data must contain a complete global batch")
    if inputs.resume_from_checkpoint is not None:
        verify(inputs.resume_from_checkpoint, config,
               fingerprint=provenance(config, train, evaluation, vision=vision))
    return Request(train, evaluation, adapter, vision)


def validate_request(config: TrainingConfig, inputs: TrainingInputs) -> Path | None:
    if config.lora_rank and not float(config.lora_alpha).is_integer():
        raise ValueError("UNSUPPORTED_CAPABILITY: LoRA alpha must be an integer")
    if config.max_length < 2:
        raise ValueError("max_length must allow both prompt and response")
    if inputs.resume_from_checkpoint is not None:
        state = validate_checkpoint(inputs.resume_from_checkpoint, config, resume=True)
        if state.step >= config.max_steps:
            raise ValueError("resume checkpoint has already completed the requested training")
    if inputs.model is not None:
        source = model_source(inputs.model, config)
        if config.model_download_source == 'ans' and source.get('weights_downloaded') is not True:
            raise ValueError('ANS model source requires materialized weights in inputs.model')
    elif config.model_download_source == 'ans':
        raise ValueError('ANS model source requires inputs.model')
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
