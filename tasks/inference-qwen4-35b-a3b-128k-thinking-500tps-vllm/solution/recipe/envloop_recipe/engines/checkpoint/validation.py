"""Validate portable weights and committed native training state separately."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..protocol.results import CheckpointCandidate
from ..trainer.config import TrainingConfig
from ..utils.fs import safe_path, safe_tree
from ..utils.json import parse_json, read_json


def _adapter_tensors(path: Path, config: TrainingConfig) -> dict[str, tuple[int, ...]]:
    """Check a complete safetensors payload and paired rank-compatible LoRA matrices."""
    weights = safe_path(path / "adapter_model.safetensors")
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= min(16 * 1024 * 1024, weights.stat().st_size - 8):
            raise ValueError("Incomplete adapter safetensors header")
        header = parse_json(stream.read(size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid adapter safetensors header")
    width = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
    tensors: dict[str, dict[str, list[int]]] = {}
    ranges: list[tuple[int, int]] = []
    inventory: dict[str, tuple[int, ...]] = {}
    for name, metadata in header.items():
        if name == "__metadata__":
            if not isinstance(metadata, dict) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in metadata.items()
            ):
                raise ValueError("Safetensors metadata must map strings to strings")
            continue
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", name)
        if match is None or not isinstance(metadata, dict):
            raise ValueError("Unsupported adapter tensor")
        shape, offsets = metadata.get("shape"), metadata.get("data_offsets")
        dtype = metadata.get("dtype")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(x) is not int or x < 1 for x in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(x) is not int or x < 0 for x in offsets)
            or not isinstance(dtype, str)
            or dtype not in width
            or offsets[1] - offsets[0] != math.prod(shape) * width[dtype]
        ):
            raise ValueError("Invalid adapter tensor shape or payload")
        module, ab = match.groups()
        targets = config.target_modules
        if isinstance(targets, str):
            matches = (
                re.fullmatch(targets, module.removeprefix("base_model.model."))
                is not None
            )
        else:
            matches = any(
                module == target or module.endswith("." + target) for target in targets
            )
        if not matches:
            raise ValueError("Adapter contains undeclared target module")
        if ab in tensors.setdefault(module, {}):
            raise ValueError("Duplicate adapter matrix")
        tensors[module][ab] = shape
        inventory[name] = tuple(shape)
        ranges.append((offsets[0], offsets[1]))
    if not tensors:
        raise ValueError("Adapter contains no LoRA tensors")
    for pair in tensors.values():
        if (
            set(pair) != {"A", "B"}
            or pair["A"][0] != config.lora_rank
            or pair["B"][1] != config.lora_rank
        ):
            raise ValueError("Incomplete adapter matrices or wrong rank")
    if not isinstance(config.target_modules, str) and any(
        not any(name == target or name.endswith("." + target) for name in tensors)
        for target in config.target_modules
    ):
        raise ValueError("Adapter target module coverage is incomplete")
    end = 0
    for start, stop in sorted(ranges):
        if start != end:
            raise ValueError("Incomplete or overlapping adapter payload")
        end = stop
    if end != weights.stat().st_size - 8 - size:
        raise ValueError("Incomplete adapter payload")
    return inventory


def _same_targets(actual: Any, expected: tuple[str, ...] | str) -> bool:
    if isinstance(expected, str):
        return actual == expected
    return (
        isinstance(actual, list)
        and all(isinstance(target, str) for target in actual)
        and sorted(actual) == sorted(expected)
    )


def _plain_lora_config(meta: dict[str, Any]) -> None:
    """Only plain causal-LM LoRA is supported; unknown effective semantics fail closed."""
    identity = {
        "base_model_name_or_path",
        "revision",
        "r",
        "lora_alpha",
        "target_modules",
        "peft_type",
        "task_type",
        "lora_dropout",
        "bias",
    }
    neutral: dict[str, Any] = {
        "alpha_pattern": {},
        "rank_pattern": {},
        "fan_in_fan_out": False,
        "use_dora": False,
        "use_rslora": False,
        "lora_bias": False,
        "modules_to_save": None,
        "layers_to_transform": None,
        "layers_pattern": None,
        "target_parameters": None,
        "exclude_modules": None,
        "trainable_token_indices": None,
        "layer_replication": None,
        "alora_invocation_tokens": None,
        "use_qalora": False,
        "qalora_group_size": 16,
        "init_lora_weights": True,
        "auto_mapping": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "loftq_config": {},
        "eva_config": None,
        "corda_config": None,
        "astra_config": None,
        "arrow_config": None,
        "ensure_weight_tying": False,
        "kasa_config": None,
        "lora_ga_config": None,
        "monteclora_config": None,
        "use_bdlora": None,
        "velora_config": None,
    }
    if set(meta) - identity - neutral.keys() - {"inference_mode", "peft_version"}:
        raise ValueError("Unsupported PEFT configuration field")
    if meta.get("task_type") != "CAUSAL_LM":
        raise ValueError("Only CAUSAL_LM adapter checkpoints are supported")
    for name, default in neutral.items():
        value = meta.get(name, default)
        if type(value) is not type(default) or value != default:
            raise ValueError(f"Unsupported PEFT semantic override: {name}")
    if "inference_mode" in meta and type(meta["inference_mode"]) is not bool:
        raise ValueError("Invalid PEFT inference_mode metadata")
    if "peft_version" in meta and not isinstance(meta["peft_version"], str):
        raise ValueError("Invalid PEFT version metadata")
    if isinstance(meta.get("lora_dropout", 0), bool):
        raise ValueError("Invalid PEFT dropout metadata")


def validate_checkpoint(
    path: Path,
    config: TrainingConfig,
    *,
    resume: bool = False,
    expected_tensors: Mapping[str, tuple[int, ...]] | None = None,
) -> CheckpointCandidate:
    root = safe_tree(path)
    if resume:
        from .resume import verify

        return CheckpointCandidate(root, "trl_state", verify(root, config))
    adapters = list(root.rglob("adapter_config.json"))
    bases = list(root.rglob("config.json"))
    if len(adapters) != 1 or bases:
        raise ValueError(
            "UNSUPPORTED_CAPABILITY: checkpoint must contain one portable LoRA adapter"
        )
    meta: Any = read_json(adapters[0])
    if (
        not isinstance(meta, dict)
        or type(meta.get("r")) is not int
        or isinstance(meta.get("lora_alpha"), bool)
        or not isinstance(meta.get("lora_alpha"), (int, float))
        or not config.lora_rank
        or meta.get("peft_type") != "LORA"
        or (
            meta.get("base_model_name_or_path"),
            meta.get("revision"),
            meta.get("r"),
            meta.get("lora_alpha"),
        )
        != (config.model, config.model_revision, config.lora_rank, config.lora_alpha)
        or not _same_targets(meta.get("target_modules"), config.target_modules)
        or meta.get("bias", "none") != "none"
        or meta.get("lora_dropout", 0) != config.lora_dropout
        or meta.get("use_dora", False)
        or meta.get("use_rslora", False)
    ):
        raise ValueError("Checkpoint frozen model, rank, alpha or targets differ")
    _plain_lora_config(meta)
    inventory = _adapter_tensors(adapters[0].parent, config)
    if expected_tensors is not None and inventory != dict(expected_tensors):
        raise ValueError("Adapter keys or shapes differ from fixed model topology")
    return CheckpointCandidate(adapters[0].parent, "adapter", 0)


def _check_safetensors_header(weights: Path) -> None:
    file_size = weights.stat().st_size
    if file_size <= 10:
        raise ValueError(f"Incomplete safetensors file: {weights.name}")
    with weights.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 2 <= header_size <= min(64 * 1024 * 1024, file_size - 8):
            raise ValueError(f"Invalid safetensors header length in {weights.name}")
        header = parse_json(stream.read(header_size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {weights.name}")
    tensors = [key for key in header if key != "__metadata__"]
    if not tensors:
        raise ValueError(f"Safetensors file contains no tensors: {weights.name}")


def validate_full_model_checkpoint(
    path: Path,
    config: TrainingConfig,
) -> CheckpointCandidate:
    """Validate a portable full-parameter HF safetensors model checkpoint."""
    if config.lora_rank:
        raise ValueError("Full model validation requires lora_rank=0")
    root = safe_tree(path)
    if list(root.rglob("adapter_config.json")):
        raise ValueError("Full model checkpoint must not contain adapter_config.json")
    model_config = root / "config.json"
    if not model_config.is_file() or not isinstance(read_json(model_config), dict):
        raise ValueError("Full model checkpoint requires a valid config.json")
    if not ((root / "tokenizer.json").is_file() or (root / "tokenizer_config.json").is_file()):
        raise ValueError("Full model checkpoint requires tokenizer metadata")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid model.safetensors.index.json weight_map")
        shard_names = sorted(
            {
                name
                for name in weight_map.values()
                if isinstance(name, str) and name.endswith(".safetensors")
            }
        )
        if len(shard_names) != len(set(weight_map.values())) or not shard_names:
            raise ValueError("Invalid shard filenames in model.safetensors.index.json")
        shards: list[Path] = []
        for name in shard_names:
            if "/" in name or "\\" in name or name in (".", ".."):
                raise ValueError(f"Unsafe shard filename: {name}")
            candidate = root / name
            if not candidate.is_file():
                raise ValueError(f"Missing safetensors shard: {name}")
            shard = safe_path(candidate)
            if not shard.is_relative_to(root):
                raise ValueError(f"Shard escapes checkpoint directory: {name}")
            shards.append(shard)
    else:
        shards = sorted(root.glob("*.safetensors"))
        if not shards:
            raise ValueError("Full model checkpoint requires safetensors weights")
    for shard in shards:
        _check_safetensors_header(safe_path(shard))
    return CheckpointCandidate(root, "model", 0)
