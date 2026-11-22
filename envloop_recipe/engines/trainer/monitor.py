"""Use only the platform-delivered, Trial-bound Trackio producer."""

from __future__ import annotations

import importlib
import os
import shutil
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..utils.process import run_process

CONTEXT = "TRACKIO_ENVLOOP_CONTEXT_FILE"
SDK = "ENVLOOP_METRICS_SDK_DIR"


def gap() -> None:
    try:
        warnings.warn(
            "TRACKIO_METRICS_GAP: training metrics delivery is unavailable",
            RuntimeWarning,
            stacklevel=2,
        )
    except RuntimeWarning:
        pass


def environment(private: Path, source: Mapping[str, str]) -> dict[str, str]:
    if not source.get(CONTEXT):
        return {}
    try:
        context = Path(source[CONTEXT])
        sdk = Path(source[SDK])
        if (
            not context.is_absolute()
            or context.is_symlink()
            or not context.is_file()
            or not sdk.is_absolute()
            or sdk.is_symlink()
            or not sdk.is_dir()
        ):
            raise ValueError("Platform metrics handoff required")
        target = private / "metrics-context.json"
        with open(target, "x", encoding="utf-8", opener=_private_open) as stream:
            stream.write(context.read_text())
        binding = {CONTEXT: str(target), SDK: str(sdk)}
        if source.get("PYTHONUSERBASE"):
            user_base = Path(source["PYTHONUSERBASE"])
            if (
                not user_base.is_absolute()
                or user_base.is_symlink()
                or not user_base.is_dir()
                or user_base.stat().st_uid != os.getuid()
                or user_base.stat().st_mode & 0o077
            ):
                raise ValueError("Private metrics Python directory required")
            binding["PYTHONUSERBASE"] = str(user_base)
        return binding
    except (OSError, KeyError, ValueError):
        gap()
        return {}


def _private_open(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def provision(
    python: Path, private: Path, env: Mapping[str, str], ambient: Mapping[str, str]
) -> dict[str, str]:
    user_base = private / "metrics-python"
    user_base.mkdir(mode=0o700)
    binding = environment(private, {**ambient, "PYTHONUSERBASE": str(user_base)})
    if not binding:
        return {}
    try:
        sdk = Path(binding[SDK])
        helper = sdk / "metrics_sdk_bootstrap.py"
        if helper.is_symlink() or not helper.is_file():
            raise ValueError("Platform metrics bootstrap required")
        command = [
                str(python),
                str(helper),
                "--install-sdk",
                str(sdk),
        ]
        if uv := shutil.which("uv"):
            command.append(uv)
        run_process(
            command,
            cwd=private,
            env={**env, "PYTHONUSERBASE": binding["PYTHONUSERBASE"]},
            log=private / "metrics-install.log",
            timeout=900,
        )
        return binding
    except (OSError, RuntimeError, ValueError):
        gap()
        return {}


def reporting_options() -> dict[str, Any]:
    return dict(
        report_to=["trackio"] if os.environ.get(CONTEXT) else [],
        trackio_space_id=None,
        trackio_bucket_id=None,
        trackio_static_space_id=False,
    )


def finish(*, reset: bool = True) -> None:
    if not os.environ.get(CONTEXT):
        return
    try:
        module = importlib.import_module("trackio")
        run = module.context_vars.current_run.get()
        if run is not None:
            run.finish(timeout=30)
            if reset:
                module.finish()
    except Exception:
        gap()
