"""Collect single-node Swift step evidence independently of Trackio."""

from __future__ import annotations

import importlib
import json
import os
import time
from collections.abc import Mapping
from functools import wraps
from pathlib import Path
from typing import Any

DIRECTORY = "swift-step-trace"
ARTIFACT = f"{DIRECTORY}.jsonl"


class StepTrace:
    def __init__(self, work: Path, *, distributed: bool) -> None:
        self.rank = int(os.environ["RANK"]) if distributed else 0
        directory = work / DIRECTORY
        directory.mkdir(mode=0o700, exist_ok=True)
        self.path = directory / f"rank-{self.rank}.jsonl"
        self.path.touch(mode=0o600, exist_ok=False)
        self.started_ns: int | None = None
        self.tokens: Any = None
        self.inputs: Any = None
        self.input_mask_verified = True
        self.samples = 0
        self.microsteps = 0
        self.last_step = 0

    def write(self, event: dict[str, int | str | bool]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"schema": "envloop.swift-step-trace/v1", "rank": self.rank, **event}) + "\n")

    def start_step(self, previous_step: int) -> None:
        if self.started_ns is not None or previous_step != self.last_step:
            raise ValueError("Inconsistent Swift step start")
        self.started_ns = time.monotonic_ns()

    def record_batch(self, inputs: Mapping[str, Any]) -> None:
        if self.started_ns is None:
            raise ValueError("Swift training batch has no optimizer step")
        labels = inputs.get("labels")
        if labels is None or labels.ndim != 2:
            raise ValueError("Swift step trace requires batched causal labels")
        mask = labels[..., 1:].ne(-100)
        weights = inputs.get("loss_scale")
        if weights is not None:
            if weights.shape != labels.shape:
                raise ValueError("Swift loss scale does not match the causal labels")
            mask = mask & weights[..., 1:].ne(0)
        count = mask.sum()
        self.tokens = count if self.tokens is None else self.tokens + count
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None or attention_mask.shape != labels.shape:
            self.input_mask_verified = False
        elif self.input_mask_verified:
            count = attention_mask.ne(0).sum()
            self.inputs = count if self.inputs is None else self.inputs + count
        self.samples += labels.shape[0]
        self.microsteps += 1

    def finish_step(self, step: int, *, optimizer_skipped: bool) -> None:
        ended_ns = time.monotonic_ns()
        if step != self.last_step + 1 or self.started_ns is None or self.tokens is None:
            raise ValueError("Inconsistent Swift optimizer step trace")
        self.write({
            "event": "optimizer_step", "step": step, "start_ns": self.started_ns, "end_ns": ended_ns,
            "supervised_tokens": int(self.tokens.item()), "microsteps": self.microsteps,
            "optimizer_skipped": optimizer_skipped, "samples": self.samples,
            **({"nonpadding_input_tokens": int(self.inputs.item())} if self.input_mask_verified else {}),
        })
        self.started_ns = None
        self.tokens = None
        self.inputs = None
        self.input_mask_verified = True
        self.samples = 0
        self.microsteps = 0
        self.last_step = step

    def publication_ack(self, step: int, start_ns: int) -> None:
        if self.rank != 0 or step != self.last_step:
            raise ValueError("Swift checkpoint acknowledgement does not match the optimizer step")
        self.write({"event": "publication_ack", "step": step, "start_ns": start_ns, "end_ns": time.monotonic_ns()})

    def attach(self, trainer: Any) -> None:
        template = trainer.template
        if template.padding_free or template.sequence_parallel_size != 1:
            raise ValueError("Swift step trace requires unpacked data-parallel causal labels")
        callback_base = importlib.import_module("transformers").TrainerCallback
        training_step = trainer.training_step
        trace = self

        @wraps(training_step)
        def observed_step(model: Any, inputs: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            trace.record_batch(inputs)
            return training_step(model, inputs, *args, **kwargs)

        class TraceSteps(callback_base):
            def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                trace.start_step(state.global_step)

            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                trace.finish_step(state.global_step, optimizer_skipped=trainer.accelerator.optimizer_step_was_skipped)

        trainer.training_step = observed_step
        trainer.add_callback(TraceSteps())


def collect(work: Path, output: Path, ranks: int) -> None:
    sources = [work / DIRECTORY / f"rank-{rank}.jsonl" for rank in range(ranks)]
    available = [source for source in sources if source.is_file() and not source.is_symlink()]
    if available:
        with (output / ARTIFACT).open("xb") as stream:
            for source in available:
                stream.write(source.read_bytes())


def summarize(trace: Path, *, first_step: int, last_step: int, ranks: int) -> dict[str, int | float]:
    """Aggregate one fixed, complete window with a local acknowledgement boundary."""
    if not 1 <= first_step <= last_step or ranks < 1:
        raise ValueError("Invalid Swift trace measurement window")
    steps: dict[tuple[int, int], dict[str, int]] = {}
    published: dict[int, dict[str, int]] = {}
    for line in trace.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("schema") != "envloop.swift-step-trace/v1":
            raise ValueError("Unknown Swift step trace schema")
        step, rank = row.get("step"), row.get("rank")
        if type(step) is not int or step < 1 or type(rank) is not int or not 0 <= rank < ranks:
            raise ValueError("Invalid Swift trace step or rank")
        if not first_step <= step <= last_step:
            continue
        start, end = row.get("start_ns"), row.get("end_ns")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Invalid Swift trace time interval")
        if row.get("event") == "optimizer_step":
            key = (step, rank)
            tokens, microsteps = row.get("supervised_tokens"), row.get("microsteps")
            if key in steps or type(tokens) is not int or tokens < 0 or type(microsteps) is not int or microsteps < 1:
                raise ValueError("Invalid or duplicate Swift optimizer step")
            if row.get("optimizer_skipped") is not False:
                raise ValueError("Swift trace contains a skipped or unconfirmed optimizer update")
            steps[key] = {"start_ns": start, "end_ns": end, "supervised_tokens": tokens}
        elif row.get("event") == "publication_ack" and rank == 0 and step not in published:
            published[step] = {"start_ns": start, "end_ns": end}
        else:
            raise ValueError("Invalid or duplicate Swift publication acknowledgement")
    for step in range(first_step, last_step + 1):
        if step not in published or any((step, rank) not in steps for rank in range(ranks)):
            raise ValueError("Incomplete Swift trace rank or publication coverage")
        if published[step]["start_ns"] < steps[step, 0]["end_ns"]:
            raise ValueError("Swift publication began before the primary optimizer step finished")
        for rank in range(ranks):
            measured = steps[step, rank]
            if measured["end_ns"] > published[step]["end_ns"] or (
                step > first_step and measured["start_ns"] < published[step - 1]["end_ns"]
            ):
                raise ValueError("Out-of-order Swift optimizer and publication evidence")
    elapsed_ns = published[last_step]["end_ns"] - min(steps[first_step, rank]["start_ns"] for rank in range(ranks))
    tokens = sum(row["supervised_tokens"] for row in steps.values())
    if tokens < 1 or elapsed_ns < 1:
        raise ValueError("Swift trace window has no measurable supervised work")
    return {
        "supervised_tokens": tokens,
        "elapsed_seconds_to_ack": elapsed_ns / 1_000_000_000,
        "supervised_tokens_per_second_to_ack": tokens * 1_000_000_000 / elapsed_ns,
    }
