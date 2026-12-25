"""Finite observed metric records with explicit optimizer-step identity."""

from __future__ import annotations

import json
from collections.abc import Mapping

from ..utils.checks import finite_number, positive_integer


def metric_record(values: Mapping[str, float], *, step: int) -> dict[str, object]:
    positive_integer("step", step, minimum=0)
    checked: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Metric names must be nonempty strings")
        finite_number(name, value, minimum=float("-inf"))
        checked[name] = value
    if not checked:
        raise ValueError("Measured metrics required")
    return dict(schema="envloop.training-metric/v1", step=step, metrics=checked)


def emit_builtin(values: Mapping[str, float], *, step: int) -> None:
    print(
        "ENVLOOP_METRIC "
        + json.dumps(metric_record(values, step=step), allow_nan=False),
        flush=True,
    )
