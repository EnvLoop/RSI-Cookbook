"""Validated five-file Agent handoff, with explicit Sandbox Recipe opt-in.

Task identities retain the platform's canonical ``sha256:<64 lowercase hex>``
digest. Content-index ``manifest_sha256`` values follow their independent schema.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def read_object(path: Path) -> dict[str, Any]:
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 1024 * 1024
    ):
        raise RuntimeError("AGENT_HANDOFF_INVALID")
    value = json.loads(path.read_text(), parse_constant=_reject)
    if not isinstance(value, dict):
        raise RuntimeError("AGENT_HANDOFF_INVALID")
    return value


def _reject(value: str) -> None:
    raise ValueError("Nonfinite JSON")


@dataclass(frozen=True)
class Handoff:
    root: Path
    output: Path
    task: Path
    job: dict[str, Any]
    params: dict[str, Any]
    inputs: dict[str, Any]



def load(*, allow_sandbox: bool = False) -> Handoff:
    try:
        root = Path(os.environ["ENVLOOP_RECIPE_ROOT"])
        output = Path(os.environ["ENVLOOP_OUTPUT_DIR"])
        job, params, inputs = (
            read_object(Path(os.environ[f"ENVLOOP_{key}_FILE"]))
            for key in ("JOB", "PARAMS", "INPUTS")
        )
        if (
            not root.is_absolute()
            or root.is_symlink()
            or not root.is_dir()
            or not output.is_absolute()
            or output.is_symlink()
        ):
            raise ValueError
        if (
            job.get("type") not in (("bench", "sandbox") if allow_sandbox else ("bench",))
            or not job.get("job_id")
            or not job.get("trial_id")
        ):
            raise ValueError
        if job["type"] == "bench":
            binding = job["task"]
            if (
                binding["input_slot"] != "task"
                or not isinstance(binding["task_id"], str)
                or not re.fullmatch("sha256:[a-f0-9]{64}", binding["task_digest"])
            ):
                raise ValueError
            delivered_digest = inputs["task"].get("digest")
            if delivered_digest is not None and delivered_digest != binding["task_digest"]:
                raise ValueError
        task = Path(inputs["task"]["path"])
        if not task.is_absolute() or task.is_symlink() or not task.is_dir():
            raise ValueError
        output.mkdir(parents=True, exist_ok=True)
        return Handoff(root, output, task, job, params, inputs)
    except (KeyError, OSError, TypeError, ValueError):
        raise RuntimeError("AGENT_HANDOFF_INVALID") from None
