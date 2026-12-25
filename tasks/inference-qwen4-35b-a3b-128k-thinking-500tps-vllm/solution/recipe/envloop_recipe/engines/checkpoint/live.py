"""Hand off a saved step to the launcher without passing publisher credentials."""

import json
import time
from collections.abc import Callable
from pathlib import Path

from ..protocol.phases import TrainingPhase, emit_phase
from ..trainer.config import TrainingConfig

CHECKPOINT_QUEUE = "ENVLOOP_SWIFT_CHECKPOINT_QUEUE"
UPLOAD_TIMEOUT = 300


def publish_step(
    queue: Path, step: int, config: TrainingConfig, export: Callable[[Path], None],
) -> None:
    name = f"checkpoint-{step}"
    staged = queue / name
    staged.mkdir(mode=0o700)
    export(staged)
    result = {
        "schema": "envloop.train-result/v1",
        "steps": step,
        "checkpoints": [{
            "directory": f"checkpoints/{name}", "name": name, "step": step,
            "kind": "sampler", "format": "peft", "model": config.model,
            "model_revision": config.model_revision,
        }],
    }
    (staged / "train-result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    emit_phase(TrainingPhase.SAVED)
    (staged / "ready").touch(exist_ok=False)
    deadline = time.monotonic() + UPLOAD_TIMEOUT + 15
    while not (staged / "committed").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Checkpoint publication did not commit {name}")
        time.sleep(0.1)
