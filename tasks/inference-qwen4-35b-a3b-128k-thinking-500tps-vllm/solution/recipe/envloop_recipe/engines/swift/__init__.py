"""Adapter for the prepared ModelScope ms-swift runtime."""

import importlib
from importlib.metadata import version

from ..trainer.config import TrainingConfig

SWIFT_VERSIONS = ("4.6.1", "4.7.0.dev0")


def installed_version() -> str:
    current = version("ms-swift")
    if current not in SWIFT_VERSIONS:
        raise ValueError(f"Expected a supported ms-swift version, got {current}")
    return current


def verify_configuration(config: TrainingConfig) -> None:
    if config.swift_model_type != "qwen4_moe":
        return
    if version("transformers") != "5.26.0":
        raise ValueError("Qwen4 requires the prepared Transformers 5.26.0 training runtime")
    models = importlib.import_module("swift.model").MODEL_MAPPING
    templates = importlib.import_module("swift.template").TEMPLATE_MAPPING
    if "qwen4_moe" not in models or "qwen4_moe" not in templates:
        raise ValueError("Qwen4 requires a Swift runtime containing native qwen4_moe model and template support")
