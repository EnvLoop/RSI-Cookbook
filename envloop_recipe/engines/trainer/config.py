"""Closed, immutable training parameters, materialized inputs and single-node resources."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from ..utils.checks import finite_number, positive_integer
from ..utils.fs import safe_tree


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    model_revision: str
    max_steps: int
    method: Literal["sft", "grpo"] = "sft"
    max_length: int = 4096
    seed: int = 17
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    lora_rank: int = 0
    lora_alpha: float = 0
    target_modules: tuple[str, ...] | str = ()
    save_steps: int = 0
    warmup_ratio: float = 0
    lr_scheduler: Literal["constant", "linear", "cosine"] = "cosine"
    lora_dropout: float = 0
    warmup_steps: int | None = None
    gradient_checkpointing: bool = False
    single_token_template: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model, str)
            or not self.model.strip()
            or self.model != self.model.strip()
        ):
            raise ValueError("model must be a nonempty logical model name")
        if not isinstance(self.model_revision, str) or not re.fullmatch(
            "[a-f0-9]{40}", self.model_revision
        ):
            raise ValueError("model_revision must be a full lowercase commit SHA")
        if self.method not in ("sft", "grpo") or self.dtype not in (
            "bfloat16",
            "float16",
            "float32",
        ):
            raise ValueError("Unsupported method or dtype")
        if self.lr_scheduler not in ("constant", "linear", "cosine"):
            raise ValueError("Unsupported lr_scheduler")
        for name in (
            "max_steps",
            "max_length",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
        ):
            positive_integer(name, getattr(self, name))
        for name in ("seed", "lora_rank", "save_steps"):
            positive_integer(name, getattr(self, name), minimum=0)
        finite_number("learning_rate", self.learning_rate, strict=True)
        finite_number("lora_alpha", self.lora_alpha)
        finite_number("warmup_ratio", self.warmup_ratio)
        finite_number("lora_dropout", self.lora_dropout)
        if self.lora_dropout >= 1:
            raise ValueError("lora_dropout must be < 1")
        if self.warmup_steps is not None:
            positive_integer("warmup_steps", self.warmup_steps, minimum=0)
            if self.warmup_ratio:
                raise ValueError("Use either warmup_steps or warmup_ratio")
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be boolean")
        if self.single_token_template is not None and (
            not isinstance(self.single_token_template, str)
            or not self.single_token_template.strip()
            or self.method != "sft"
        ):
            raise ValueError("single_token_template requires a nonempty SFT template")
        if self.warmup_ratio > 1:
            raise ValueError("warmup_ratio must be <= 1")
        if isinstance(self.target_modules, str):
            try:
                re.compile(self.target_modules)
            except re.error as exc:
                raise ValueError("Invalid target_modules regex") from exc
        elif (
            not isinstance(self.target_modules, (tuple, list))
            or any(
                not isinstance(name, str)
                or not re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", name
                )
                for name in self.target_modules
            )
            or len(set(self.target_modules)) != len(self.target_modules)
        ):
            raise ValueError(
                "target_modules must contain unique explicit module suffix names"
            )
        else:
            object.__setattr__(self, "target_modules", tuple(self.target_modules))
        if self.lora_rank:
            if self.lora_alpha <= 0 or not self.target_modules:
                raise ValueError(
                    "LoRA requires explicit positive lora_alpha and target_modules"
                )
        elif self.lora_alpha or self.target_modules or self.lora_dropout:
            raise ValueError("Full finetuning does not accept LoRA settings")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> TrainingConfig:
        if not isinstance(mapping, Mapping):
            raise ValueError("Training parameters must be an object")
        unknown = set(mapping) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown training fields: {sorted(unknown)}")
        if not {"model", "model_revision", "max_steps"} <= set(mapping):
            raise ValueError("model, model_revision and max_steps are required")
        return cls(**dict(mapping))


@dataclass(frozen=True)
class TrainingInputs:
    train_dataset: Path
    eval_dataset: Path | None = None
    checkpoint: Path | None = None
    resume_from_checkpoint: Path | None = None
    model: Path | None = None

    def __post_init__(self) -> None:
        if self.train_dataset is None:
            raise ValueError("train_dataset directory is required")
        if self.checkpoint is not None and self.resume_from_checkpoint is not None:
            raise ValueError(
                "checkpoint and resume_from_checkpoint are mutually exclusive"
            )
        for name in (
            "train_dataset",
            "eval_dataset",
            "checkpoint",
            "resume_from_checkpoint",
            "model",
        ):
            path = getattr(self, name)
            if path is not None:
                object.__setattr__(self, name, safe_tree(path))


@dataclass(frozen=True)
class TrainingResources:
    gpus: int = 1
    cpus: int = 1
    memory_mb: int = 1024

    def __post_init__(self) -> None:
        for name in ("gpus", "cpus", "memory_mb"):
            positive_integer(name, getattr(self, name))


@dataclass(frozen=True)
class TrainingContext:
    config: TrainingConfig
    inputs: TrainingInputs
    output_dir: Path
    resources: TrainingResources = TrainingResources()
    hf_token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        path = Path(self.output_dir)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("output_dir must be an absolute contained path")
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise ValueError("output_dir contains a link")
        object.__setattr__(self, "output_dir", path)


def global_batch_size(config: TrainingConfig, resources: TrainingResources) -> int:
    return (
        resources.gpus
        * config.per_device_train_batch_size
        * config.gradient_accumulation_steps
    )
