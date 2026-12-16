"""Harbor separate-verifier output helpers for `reward.json` and `reward-report.json`."""

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any

from rsi_cookbook.cli import write_json_atomic


def load_json_object(path: Path) -> dict[str, Any]:
    """Load and validate a top-level JSON object from `path`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def write_verifier_outputs(
    *,
    reward: int | float,
    dimensions: Mapping[str, float] | None = None,
    report: Mapping[str, Any] | None = None,
    log_dir: Path = Path("/logs/verifier"),
) -> dict[str, float | int]:
    """Atomically write Harbor `reward.json` and optional `reward-report.json`."""
    if isinstance(reward, bool) or not math.isfinite(float(reward)):
        raise ValueError(f"Verifier reward must be a finite number, got {reward!r}")
    payload: dict[str, float | int] = {"reward": reward}
    if dimensions is not None:
        for key, value in dimensions.items():
            if key == "reward":
                continue
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"Dimension {key!r} must be a finite number, got {value!r}")
            payload[key] = float(value)
    log_dir.mkdir(parents=True, exist_ok=True)
    reward_path = log_dir / "reward.json"
    if report is not None:
        report_path = log_dir / "reward-report.json"
        write_json_atomic(report_path, dict(report))
    write_json_atomic(reward_path, payload)
    return payload
