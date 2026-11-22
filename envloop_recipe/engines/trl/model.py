"""Fixed public model snapshots and their PEFT adapter topology."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from ..trainer.config import TrainingConfig
from ..utils.fs import safe_tree


def resolve_model(config: TrainingConfig, private: Path, *, hf_token: str | None = None) -> Path:
    """Fetch the fixed source using only an explicitly supplied read credential."""
    hub: Any = importlib.import_module("huggingface_hub")
    model = private / "model"
    hub.snapshot_download(
        repo_id=config.model,
        revision=config.model_revision,
        token=hf_token if hf_token is not None else False,
        endpoint="https://huggingface.co",
        local_dir=str(model),
        cache_dir=str(private / "download-cache"),
    )
    safe_tree(model)
    if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise ValueError("Fixed model snapshot has no supported safetensors weights")
    return model


def adapter_topology(config: TrainingConfig, model: Path) -> dict[str, tuple[int, ...]]:
    """Derive saved PEFT keys from the fixed snapshot, without allocating base weights."""
    transformers: Any = importlib.import_module("transformers")
    accelerate: Any = importlib.import_module("accelerate")
    peft: Any = importlib.import_module("peft")
    hf_config = transformers.AutoConfig.from_pretrained(
        str(model),
        local_files_only=True,
        trust_remote_code=False,
    )
    model_class = model_type(transformers, hf_config, config)
    with accelerate.init_empty_weights(include_buffers=True):
        base = model_class.from_config(hf_config, trust_remote_code=False)
        adapted = peft.get_peft_model(
            base,
            lora_config(peft, config),
        )
        state = peft.get_peft_model_state_dict(adapted, save_embedding_layers=False)
        return {name: tuple(tensor.shape) for name, tensor in state.items()}


def lora_config(peft: Any, config: TrainingConfig) -> Any:
    targets = config.target_modules
    return peft.LoraConfig(
        task_type="CAUSAL_LM",
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        target_modules=targets if isinstance(targets, str) else list(targets),
        bias="none",
        lora_dropout=config.lora_dropout,
    )


def model_type(transformers: Any, config: Any, training: TrainingConfig) -> Any:
    """Use public Auto classes; multimodal architectures may still receive text only."""
    return (
        transformers.AutoModelForImageTextToText
        if training.single_token_template is None and hasattr(config, "vision_config")
        else transformers.AutoModelForCausalLM
    )
