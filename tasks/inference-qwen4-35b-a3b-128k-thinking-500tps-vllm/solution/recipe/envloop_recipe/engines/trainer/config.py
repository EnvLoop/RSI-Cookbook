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
    enable_thinking: bool | None = None
    gradient_checkpointing: bool = False
    lora_dropout: float = 0
    warmup_steps: int | None = None
    single_token_template: str | None = None
    trainer: Literal["trl", "swift"] = "trl"
    swift_model_type: str | None = None
    swift_template: str | None = None
    swift_tool_traces: bool = False
    swift_eval_steps: int = 0
    swift_dataloader_workers: int | None = None
    swift_attention: Literal["sdpa", "flash_attn"] | None = None
    swift_logits_to_keep: bool = False
    trust_remote_code: bool = False
    min_pixels: int | None = None
    max_pixels: int | None = None
    model_download_transport: Literal["auto", "http"] = "auto"
    model_download_source: Literal["huggingface", "ans"] = "huggingface"
    reuse_model_snapshot: bool = False
    loss_scope: Literal["last_round", "all_assistant"] = "last_round"
    packing: bool = False
    use_liger_kernel: bool = False
    freeze_vit: bool = False
    weight_decay: float = 0.0
    max_grad_norm: float | None = None

    def __post_init__(self) -> None:
        if self.model_download_source not in ("huggingface", "ans"):
            raise ValueError("model_download_source must be huggingface or ans")
        if self.model_download_transport not in ("auto", "http"):
            raise ValueError("model_download_transport must be auto or http")
        if type(self.reuse_model_snapshot) is not bool or (
            self.reuse_model_snapshot
            and (self.trainer != "swift" or self.model_download_source != "huggingface")
        ):
            raise ValueError("reuse_model_snapshot requires a Hugging Face base with the Swift trainer")
        if type(self.swift_tool_traces) is not bool or (self.swift_tool_traces and self.trainer != "swift"):
            raise ValueError("swift_tool_traces requires the Swift trainer")
        if self.trainer not in ("trl", "swift"):
            raise ValueError("Unsupported trainer")
        if type(self.trust_remote_code) is not bool or (self.trust_remote_code and self.trainer != "swift"):
            raise ValueError("trust_remote_code requires the Swift trainer")
        if self.loss_scope not in ("last_round", "all_assistant"):
            raise ValueError("loss_scope must be last_round or all_assistant")
        if self.loss_scope == "all_assistant" and (
            self.trainer != "swift"
            or self.method != "sft"
            or self.single_token_template is not None
        ):
            raise ValueError("all_assistant loss_scope requires the Swift SFT trainer")
        for flag_name in ("packing", "use_liger_kernel", "freeze_vit"):
            flag_value = getattr(self, flag_name)
            if type(flag_value) is not bool:
                raise ValueError(f"{flag_name} must be a boolean")
            if flag_value and (self.trainer != "swift" or self.method != "sft"):
                raise ValueError(f"{flag_name} requires the Swift SFT trainer")
        finite_number("weight_decay", self.weight_decay)
        if self.max_grad_norm is not None:
            finite_number("max_grad_norm", self.max_grad_norm, strict=True)
        if self.trainer == "swift":
            if (
                self.method != "sft"
                or isinstance(self.target_modules, str)
                or self.single_token_template is not None
            ):
                raise ValueError("Swift requires SFT without regex targets or single-token templates")
            for name, value in (
                ("swift_model_type", self.swift_model_type),
                ("swift_template", self.swift_template),
            ):
                if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
                    raise ValueError(f"Swift requires a registered {name}")
        elif self.swift_model_type is not None or self.swift_template is not None:
            raise ValueError("swift_model_type and swift_template require the Swift trainer")
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean or None")
        qwen4 = self.trainer == "swift" and self.swift_model_type == "qwen4_moe"
        if qwen4 and (self.swift_template != "qwen4_moe" or not self.trust_remote_code or self.swift_tool_traces):
            raise ValueError("Qwen4 requires its native template, trusted pinned processor code and image-text SFT")
        qwen38 = self.trainer == "swift" and self.swift_template == "qwen3_8"
        if self.trainer == "swift" and self.enable_thinking is not None and not (qwen4 or qwen38):
            raise ValueError("Swift enable_thinking is supported only for Qwen3.8 or Qwen4 templates")
        if qwen38 and self.swift_tool_traces and self.enable_thinking is True:
            raise ValueError("Swift enable_thinking=false is supported for Qwen3.8 tool traces")
        if self.min_pixels is not None or self.max_pixels is not None:
            if self.trainer != "swift" or self.swift_template not in ("qwen3_8", "qwen4_moe"):
                raise ValueError("min_pixels and max_pixels require the Swift Qwen3.8 template or Qwen4 template")
            positive_integer("min_pixels", self.min_pixels)
            positive_integer("max_pixels", self.max_pixels)
            if self.min_pixels is not None and self.max_pixels is not None and self.min_pixels > self.max_pixels:
                raise ValueError("min_pixels must not exceed max_pixels")
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing must be a boolean")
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
        for name in ("seed", "lora_rank", "save_steps", "swift_eval_steps"):
            positive_integer(name, getattr(self, name), minimum=0)
        if self.swift_dataloader_workers is not None:
            positive_integer("swift_dataloader_workers", self.swift_dataloader_workers, minimum=0)
            if self.trainer != "swift" or self.swift_dataloader_workers > 8:
                raise ValueError("swift_dataloader_workers requires Swift and at most eight workers")
        if self.swift_attention is not None and (
            self.trainer != "swift" or self.swift_model_type == "qwen4_moe"
            or self.swift_attention not in ("sdpa", "flash_attn")
        ):
            raise ValueError("swift_attention requires a supported configurable Swift model")
        if type(self.swift_logits_to_keep) is not bool or (
            self.swift_logits_to_keep and (self.trainer != "swift" or self.swift_model_type != "qwen3_5")
        ):
            raise ValueError("swift_logits_to_keep requires Swift Qwen3.5")
        if self.swift_eval_steps and (
            self.trainer != "swift" or self.save_steps != 1 or self.max_steps % self.swift_eval_steps
        ):
            raise ValueError("swift_eval_steps requires Swift, save_steps=1 and whole evaluation intervals")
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
    swift_step_trace: bool = False
    swift_eval_after_save: bool = False

    def __post_init__(self) -> None:
        if type(self.swift_step_trace) is not bool or (self.swift_step_trace and (
            self.config.trainer != "swift" or self.config.save_steps != 1 or (
                self.config.swift_template != "qwen3_5"
                and not (self.config.swift_template == "qwen3_8" and self.config.swift_tool_traces)
            )
        )):
            raise ValueError("swift_step_trace requires an unpacked Swift Qwen3.5 or Qwen3.8 configuration with save_steps=1")
        if type(self.swift_eval_after_save) is not bool or (self.swift_eval_after_save and (
            self.config.trainer != "swift" or self.config.swift_template != "qwen3_8"
            or not self.config.swift_tool_traces or self.config.save_steps != 1 or self.config.swift_eval_steps
        )):
            raise ValueError("swift_eval_after_save requires Swift Qwen3.8 tool traces, save_steps=1 and swift_eval_steps=0")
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
