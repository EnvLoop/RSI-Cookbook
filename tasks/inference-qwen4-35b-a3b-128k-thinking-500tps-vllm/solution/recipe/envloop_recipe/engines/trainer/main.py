"""Validate, materialize fixed model, dispatch training and verify the saved output."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from ..checkpoint.live import CHECKPOINT_QUEUE
from ..checkpoint.validation import validate_checkpoint, validate_full_model_checkpoint
from ..protocol.handoff import load_context
from ..protocol.phases import TrainingPhase, emit_phase
from ..protocol.results import (
    CheckpointCandidate,
    TrainingResult,
    write_failure,
    write_results,
)
from ..swift import installed_version as swift_installed_version
from ..swift import verify_configuration as verify_swift_configuration
from ..swift.step_trace import collect as collect_swift_step_trace
from ..trl import TRL_VERSION
from ..trl.model import adapter_topology, resolve_model
from ..trl.outputs import completed, read_observations
from ..utils.json import read_json
from ..utils.process import child_environment, run_process
from .config import TrainingContext
from .model_source import model_source
from .monitor import environment as metrics_environment
from .preflight import preflight

RECIPE_ROOT = Path(__file__).resolve().parents[3]


def verify_installation() -> None:
    if importlib.metadata.version("trl") != TRL_VERSION:
        raise ValueError(f"Expected frozen TRL {TRL_VERSION}")


def run(context: TrainingContext, *, defer_success: bool = False) -> TrainingResult:
    """Write a fresh result only; retain failure evidence without overwriting history."""
    if context.output_dir.exists() and any(context.output_dir.iterdir()):
        raise ValueError("Training requires a fresh output directory")
    try:
        result = train(context)
        write_results(context.output_dir, result, defer_success=defer_success)
        return result
    except BaseException:
        write_failure(context.output_dir)
        raise


def train(context: TrainingContext) -> TrainingResult:
    config, output = context.config, context.output_dir
    request = preflight(context)
    if (context.swift_step_trace or context.swift_eval_after_save) and CHECKPOINT_QUEUE not in os.environ:
        raise ValueError("Swift timing and final evaluation require the live checkpoint publisher")
    swift_version = None
    if config.trainer == "swift":
        swift_version = swift_installed_version()
        verify_swift_configuration(config)
    else:
        verify_installation()
    output.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="envloop-train-") as temporary,
        ExitStack() as worker_resources,
    ):
        private = Path(temporary).resolve()
        if private.is_relative_to(output):
            raise ValueError("Private training state must be outside output_dir")
        emit_phase(TrainingPhase.RESOLVING_MODEL)
        if context.inputs.model is not None:
            model = resolve_model(
                config, private, model_input=context.inputs.model, hf_token=context.hf_token
            )
        else:
            model = resolve_model(config, private, hf_token=context.hf_token)
        if context.inputs.model is not None:
            source = model_source(context.inputs.model, config)
            from_platform = config.model_download_source == 'ans'
            (output / 'base-model-source.json').write_text(json.dumps({
                'source': source,
                'public_snapshot_resolved': not from_platform,
                'model_download_source': 'ans' if from_platform else 'huggingface'})
                + '\n')
        topology = adapter_topology(config, model) if config.lora_rank else None
        if request.adapter is not None:
            validate_checkpoint(request.adapter, config, expected_tensors=topology)
        payload = private / "request.json"
        payload.write_text(
            json.dumps(
                dict(
                    config=asdict(config),
                    model=str(model),
                    output=str(output),
                    adapter=str(request.adapter) if request.adapter else None,
                    resume_from_checkpoint=(str(context.inputs.resume_from_checkpoint)
                                            if context.inputs.resume_from_checkpoint else None),
                    train=request.train,
                    evaluation=request.evaluation,
                    vision=request.vision,
                    trace_images=request.trace_images,
                    trace_bundles=request.trace_bundles,
                    swift_step_trace=context.swift_step_trace,
                    swift_eval_after_save=context.swift_eval_after_save,
                    gpus=context.resources.gpus,
                    checkpoint_topology=topology if CHECKPOINT_QUEUE in os.environ else None,
                )
            )
        )
        env = child_environment(private)
        env.update(metrics_environment(private, os.environ))
        env["PYTHONPATH"] = str(RECIPE_ROOT)
        command = [sys.executable]
        if config.trainer == "swift":
            command.append("-P")
            if CHECKPOINT_QUEUE in os.environ:
                env[CHECKPOINT_QUEUE] = os.environ[CHECKPOINT_QUEUE]
            env["TMPDIR"] = worker_resources.enter_context(
                tempfile.TemporaryDirectory(prefix="envloop-swift-", dir="/tmp")
            )
        command.extend(
            ["-m", f"envloop_recipe.engines.{config.trainer}.worker", str(payload)]
        )
        try:
            run_process(command, cwd=private, env=env, log=output / "native.log", stream_phases=True)
        finally:
            if context.swift_step_trace:
                collect_swift_step_trace(private, output, context.resources.gpus)
        from ..checkpoint.resume import verify

        start_step = (verify(context.inputs.resume_from_checkpoint, config)
                      if context.inputs.resume_from_checkpoint else 0)
        observations = read_observations(output / "native-metrics.jsonl", start_step=start_step)
        candidate = completed(
            output, config, observations, expected_tensors=topology, swift_version=swift_version
        )
        candidates = [candidate]
        if config.trainer == "trl":
            state = output / "checkpoints" / f"training-state-{candidate.step}"
            verify(state, config)
            candidates.append(CheckpointCandidate(state, "trl_state", candidate.step))
        if config.swift_eval_steps:
            receipt = read_json(output / "completion.json")
            for saved_step in receipt["retained_steps"]:
                if saved_step != candidate.step:
                    path = output / "checkpoints" / f"checkpoint-{saved_step}"
                    if config.lora_rank:
                        validate_checkpoint(path, config, expected_tensors=topology)
                        candidates.append(CheckpointCandidate(path, "adapter", saved_step))
                    else:
                        validate_full_model_checkpoint(path, config)
                        candidates.append(CheckpointCandidate(path, "model", saved_step))
    result = TrainingResult(
        candidate.step,
        observations[candidate.step]["loss"],
        tuple(candidates),
        observations[candidate.step],
        config.model,
        config.model_revision,
    )
    return result


if __name__ == "__main__":
    run(load_context(), defer_success=True)
