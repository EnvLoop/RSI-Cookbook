"""Measured TRL optimizer observations and final portable save validation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..checkpoint.validation import validate_checkpoint, validate_full_model_checkpoint
from ..protocol.results import CheckpointCandidate
from ..trainer.config import TrainingConfig
from ..utils.checks import finite_number
from ..utils.fs import safe_path, safe_tree
from ..utils.json import parse_json, read_json
from . import TRL_VERSION


def read_observations(path: Path, *, start_step: int = 0) -> dict[int, dict[str, float]]:
    """Map native metric keys to envloop names; every optimizer step must be observed."""
    observations: dict[int, dict[str, float]] = {}
    for line in safe_path(path).read_text(encoding="utf-8").splitlines():
        record = parse_json(line)
        if (
            not isinstance(record, dict)
            or type(record.get("step")) is not int
            or not isinstance(record.get("data"), dict)
        ):
            raise ValueError("Malformed optimizer observation")
        step, data = record["step"], record["data"]
        values: dict[str, float] = {}
        for name in ("loss", "grad_norm", "learning_rate", "epoch"):
            if name in data:
                finite_number(
                    name, data[name], minimum=float("-inf") if name == "loss" else 0
                )
                values[name] = float(data[name])
        if "loss" not in values:
            raise ValueError("Missing finite loss observation")
        if step <= 0 or step in observations or "grad_norm" not in values:
            raise ValueError(
                "Missing finite gradient norm or duplicate optimizer observation"
            )
        observations[step] = values
    if not observations or any(
        expected != step for expected, step in enumerate(sorted(observations), start_step + 1)
    ):
        raise ValueError("Missing contiguous optimizer observations")
    return observations


def completed(
    output: Path,
    config: TrainingConfig,
    observations: dict[int, dict[str, float]],
    *,
    expected_tensors: Mapping[str, tuple[int, ...]] | None = None,
    swift_version: str | None = None,
) -> CheckpointCandidate:
    identity = read_json(output / "completion.json")
    if (
        not isinstance(identity, dict)
        or (
            swift_version is None or identity.get("swift_version") != swift_version
            if config.trainer == "swift"
            else identity.get("trl_version") != TRL_VERSION
        )
        or (identity.get("model"), identity.get("model_revision"))
        != (config.model, config.model_revision)
    ):
        raise ValueError("Final save has different frozen model/runtime identity")
    step = identity.get("step")
    if (
        type(step) is not int
        or step != config.max_steps
        or not observations
        or step != max(observations)
    ):
        raise ValueError(
            "Actual optimizer step, final save and requested steps must agree"
        )
    target = output / "checkpoints" / f"checkpoint-{step}"
    if not target.is_dir():
        raise ValueError("Final checkpoint directory is missing")
    target = safe_tree(target)
    if config.lora_rank:
        validate_checkpoint(target, config, expected_tensors=expected_tensors)
    else:
        validate_full_model_checkpoint(target, config)
    return CheckpointCandidate(target, "adapter" if config.lora_rank else "model", step)
