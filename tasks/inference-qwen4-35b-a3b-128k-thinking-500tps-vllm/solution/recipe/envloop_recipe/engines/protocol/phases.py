"""Fixed lifecycle diagnostics; measured metrics belong to native Trackio."""

from enum import StrEnum


class TrainingPhase(StrEnum):
    PROVISIONING = "runtime_provisioning"
    RESOLVING_MODEL = "model_resolution"
    DISPATCH = "training_dispatch"
    OPTIMIZER_STARTED = "optimizer_started"
    OPTIMIZER_COMPLETED = "optimizer_completed"
    SAVING = "checkpoint_saving"
    SAVED = "checkpoint_saved"
    PUBLISHING = "checkpoint_publication"
    CHECKPOINT_PUBLISHED = "checkpoint_published"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


PHASE_LINES = frozenset(
    f"ENVLOOP_TRAINING_PHASE {phase.value}\n".encode() for phase in TrainingPhase
    if phase not in (TrainingPhase.SUCCEEDED, TrainingPhase.FAILED)
)


def emit_phase(phase: TrainingPhase) -> None:
    print(f"ENVLOOP_TRAINING_PHASE {phase.value}", flush=True)
