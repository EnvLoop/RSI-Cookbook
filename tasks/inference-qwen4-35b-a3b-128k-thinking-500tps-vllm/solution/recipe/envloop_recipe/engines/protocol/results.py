"""Measured completion receipts and local candidates; this module never publishes."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from ..utils.checks import finite_number, positive_integer
from ..utils.fs import safe_tree


@dataclass(frozen=True)
class CheckpointCandidate:
    path: Path
    kind: Literal["adapter", "model", "training_state", "trl_state"]
    step: int

    def __post_init__(self) -> None:
        positive_integer("step", self.step, minimum=0)
        if self.kind not in ("adapter", "model", "training_state", "trl_state"):
            raise ValueError("Unsupported checkpoint candidate kind")
        object.__setattr__(self, "path", safe_tree(self.path))


@dataclass(frozen=True)
class TrainingResult:
    steps_completed: int
    final_loss: float
    checkpoints: tuple[CheckpointCandidate, ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)
    model: str = ""
    model_revision: str = ""

    def __post_init__(self) -> None:
        positive_integer("steps_completed", self.steps_completed)
        finite_number("final_loss", self.final_loss, minimum=float("-inf"))
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Metric names must be nonempty strings")
            finite_number(name, value, minimum=float("-inf"))
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


def write_results(
    output: Path, result: TrainingResult, *, defer_success: bool = False
) -> None:
    """Write once after validating explicit observed steps and contained candidate paths."""
    output = Path(output)
    if (
        not output.is_absolute()
        or ".." in output.parts
        or any(p.is_symlink() for p in (output, *output.parents))
    ):
        raise ValueError("Unsafe output directory")
    if (
        not isinstance(result.model, str)
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", result.model
        )
        or not isinstance(result.model_revision, str)
        or not re.fullmatch("[a-f0-9]{40}", result.model_revision)
    ):
        raise ValueError(
            "Frozen model and full revision are required for result writing"
        )
    if result.steps_completed > 2**53 - 1 or len(result.checkpoints) > 64:
        raise ValueError("Training result exceeds protocol step or candidate limits")
    checkpoints: list[dict[str, Any]] = []
    seen: set[Path] = set()
    names: set[str] = set()
    for candidate in result.checkpoints:
        path = safe_tree(candidate.path)
        if (
            not path.is_relative_to(output)
            or path == output
            or any(
                path.is_relative_to(other) or other.is_relative_to(path)
                for other in seen
            )
            or not 0 < candidate.step <= result.steps_completed
            or not any(p.is_file() for p in path.rglob("*"))
        ):
            raise ValueError("Invalid, replayed or uncontained checkpoint candidate")
        directory = path.relative_to(output).as_posix()
        if (
            len(directory) > 512
            or any(
                not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                for part in directory.split("/")
            )
            or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", path.name)
            or path.name in names
        ):
            raise ValueError("Invalid or duplicate checkpoint save name or directory")
        seen.add(path)
        names.add(path.name)
        checkpoints.append(
            dict(
                directory=directory,
                name=path.name,
                step=candidate.step,
                kind="training" if candidate.kind in ("training_state", "trl_state") else "sampler",
                model=result.model,
                model_revision=result.model_revision,
                format={
                    "adapter": "peft",
                    "model": "hf",
                    "training_state": "verl-state",
                    "trl_state": "trl-state",
                }[candidate.kind],
            )
        )
    if not checkpoints or max(c["step"] for c in checkpoints) != result.steps_completed:
        raise ValueError(
            "Observed completion must agree with the latest saved checkpoint"
        )
    metrics = dict(result.metrics, loss=result.final_loss, steps=result.steps_completed)
    train = dict(
        schema="envloop.train-result/v1",
        steps=result.steps_completed,
        checkpoints=checkpoints,
    )
    train_bytes = json.dumps(
        train,
        allow_nan=False,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(train_bytes) > 65536:
        raise ValueError("Canonical training result exceeds 65536 bytes")
    receipt_bytes = (
        json.dumps(
            dict(status="succeeded", metrics=metrics), allow_nan=False, sort_keys=True
        ).encode("utf-8")
        + b"\n"
    )
    output.mkdir(parents=True, exist_ok=True)
    safe_tree(output)
    targets = (
        output / "train-result.json",
        output / ("training-receipt.json" if defer_success else "result.json"),
    )
    if any(p.exists() or p.is_symlink() for p in targets):
        raise ValueError("Result output replay is forbidden")
    for path, content in zip(targets, (train_bytes, receipt_bytes), strict=True):
        try:
            with path.open("xb") as stream:
                stream.write(content)
        except FileExistsError as exc:
            raise ValueError("Result output replay is forbidden") from exc


def write_failure(output: Path) -> None:
    """Record failure without overwriting a receipt that already exists."""
    output.mkdir(parents=True, exist_ok=True)
    safe_tree(output)
    receipt = output / "result.json"
    if not receipt.exists():
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write('{"status":"failed"}\n')
