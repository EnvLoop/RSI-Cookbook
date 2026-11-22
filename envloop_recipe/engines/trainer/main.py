"""Training lifecycle: validate, materialize fixed model, run TRL, verify saved output."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from ..checkpoint.validation import validate_checkpoint
from ..protocol.handoff import load_context
from ..protocol.phases import TrainingPhase, emit_phase
from ..protocol.results import TrainingResult, write_failure, write_results
from ..trl import TRL_VERSION
from ..trl.model import adapter_topology, resolve_model
from ..trl.outputs import completed, read_observations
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
    verify_installation()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="envloop-trl-") as temporary:
        private = Path(temporary).resolve()
        if private.is_relative_to(output):
            raise ValueError("Private training state must be outside output_dir")
        emit_phase(TrainingPhase.RESOLVING_MODEL)
        model = resolve_model(config, private, hf_token=context.hf_token)
        if context.inputs.model is not None:
            source = model_source(context.inputs.model, config)
            (output / 'base-model-source.json').write_text(json.dumps({
                'source': source, 'public_snapshot_resolved': True}) + '\n')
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
                    train=request.train,
                    evaluation=request.evaluation,
                )
            )
        )
        env = child_environment(private)
        env.update(metrics_environment(private, os.environ))
        env["PYTHONPATH"] = str(RECIPE_ROOT)
        run_process(
            [sys.executable, "-m", "envloop_recipe.engines.trl.worker", str(payload)],
            cwd=private,
            env=env,
            log=output / "native.log",
            stream_phases=True,
        )
        observations = read_observations(output / "native-metrics.jsonl")
        candidate = completed(output, config, observations, expected_tensors=topology)
    result = TrainingResult(
        candidate.step,
        observations[candidate.step]["loss"],
        (candidate,),
        observations[candidate.step],
        config.model,
        config.model_revision,
    )
    return result


if __name__ == "__main__":
    run(load_context(), defer_success=True)
