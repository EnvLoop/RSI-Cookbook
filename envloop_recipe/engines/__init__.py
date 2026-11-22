"""Shared execution mechanisms with a typed native training API.

The inference module provides the generic vLLM launcher. Heavy execution
libraries are loaded only by execution calls."""

from .protocol.results import CheckpointCandidate, TrainingResult, write_results
from .trainer.config import (
    TrainingConfig,
    TrainingContext,
    TrainingInputs,
    TrainingResources,
)

__all__ = [
    "CheckpointCandidate",
    "TrainingConfig",
    "TrainingContext",
    "TrainingInputs",
    "TrainingResources",
    "TrainingResult",
    "write_results",
    "run",
]


def run(context: TrainingContext) -> TrainingResult:
    """Execute TRL training lazily and write the public result once."""
    from .trainer.main import run as execute

    return execute(context)
