"""Use only the platform-delivered, Trial-bound Trackio producer."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import site
import stat
import sys
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..utils.process import run_process

CONTEXT = "TRACKIO_ENVLOOP_CONTEXT_FILE"
SDK = "ENVLOOP_METRICS_SDK_DIR"
SITE = "ENVLOOP_METRICS_SITE_DIR"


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
            if source.get(SITE):
                overlay = user_base / "site"
                if Path(source[SITE]) != overlay or overlay.is_symlink() or not overlay.is_dir():
                    raise ValueError("Private metrics site directory required")
                binding[SITE] = str(overlay)
        return binding
    except (OSError, KeyError, ValueError):
        gap()
        return {}


def _private_open(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def provision(
    python: Path, private: Path, env: Mapping[str, str], ambient: Mapping[str, str],
    *, isolated: bool = False,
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
        uv = shutil.which("uv")
        if isolated:
            overlay = user_base / "site"
            binding[SITE] = str(overlay)
            command = [str(python), "-c",
                       "import runpy,sys\n"
                       "bootstrap = runpy.run_path(sys.argv[1])\n"
                       "def install(command):\n"
                       "    if command[:3] == [sys.executable, '-m', 'pip']:\n"
                       "        command = [sys.argv[5], '-m', 'pip', '--python', sys.executable, *command[3:]]\n"
                       "    bootstrap['install'](command)\n"
                       "bootstrap['install_sdk'](sys.argv[2], runner=install, "
                       "site_directory=sys.argv[3], uv=sys.argv[4] or None)\n",
                       str(helper), str(sdk), str(overlay), uv or "", sys.executable]
        else:
            command = [str(python), str(helper), "--install-sdk", str(sdk)]
            if uv:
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


def activate_site() -> None:
    if os.environ.get(CONTEXT) and (overlay := os.environ.get(SITE)):
        site.addsitedir(overlay)


def reporting_options() -> dict[str, Any]:
    return dict(
        report_to=["trackio"] if os.environ.get(CONTEXT) else [],
        trackio_space_id=None,
        trackio_bucket_id=None,
        trackio_static_space_id=False,
    )


def _delivery_status(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Metrics delivery receipt required")
    committed, pending, dropped = (
        value.get(key) for key in ("committed", "pending", "dropped")
    )
    if (
        type(committed) is not bool
        or type(pending) is not int
        or type(dropped) is not int
        or pending < 0
        or dropped < 0
        or committed
        and (pending or dropped)
    ):
        raise ValueError("Invalid metrics delivery receipt")
    result: dict[str, Any] = dict(committed=committed, pending=pending, dropped=dropped)
    if "error_category" in value:
        category = value["error_category"]
        if category not in {
            "timeout",
            "transport",
            "permission",
            "rejected",
            "invalid_ack",
            "spool",
            "dropped",
        }:
            raise ValueError("Invalid metrics delivery category")
        result["error_category"] = category
    return result


def _save_delivery(status: dict[str, Any]) -> None:
    context_path = Path(os.environ[CONTEXT])
    if context_path.is_symlink() or stat.S_IMODE(context_path.stat().st_mode) != 0o600:
        raise ValueError("Private metrics context required")
    context = json.loads(context_path.read_text())
    directory = Path(context["spool_dir"])
    if (
        not directory.is_absolute()
        or directory.is_symlink()
        or not directory.is_dir()
        or stat.S_IMODE(directory.stat().st_mode) != 0o700
    ):
        raise ValueError("Private metrics spool required")
    receipt = {
        "run_id": context["run_id"],
        "trial_id": context.get("trial_id"),
        **status,
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="recipe-delivery-", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(receipt, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / "recipe-delivery-status")
    finally:
        temporary.unlink(missing_ok=True)


def finish(*, reset: bool = True) -> dict[str, Any] | None:
    if not os.environ.get(CONTEXT):
        return
    try:
        module = importlib.import_module("trackio")
        run = module.context_vars.current_run.get()
        if run is not None:
            result = run.finish(timeout=30)
            status = _delivery_status(result) if result is not None else None
            if status is not None:
                _save_delivery(status)
                if not status["committed"]:
                    gap()
                    return status
            if reset:
                module.finish()
            return status
    except Exception:
        gap()
    return None


def finalize(
    python: Path,
    private: Path,
    env: Mapping[str, str],
    binding: Mapping[str, str],
    output: Path,
) -> dict[str, Any] | None:
    """Drain the original spool while its prepared, unprivileged runtime still exists."""
    if not binding.get(CONTEXT):
        return None
    try:
        context_path = Path(binding[CONTEXT])
        context = json.loads(context_path.read_text())
        helper = Path(binding[SDK]) / "metrics_sdk_bootstrap.py"
        if helper.is_symlink() or not helper.is_file():
            raise ValueError("Platform metrics finalizer required")
        handoff = output / ".envloop-metrics"
        handoff.mkdir(mode=0o700, exist_ok=True)
        info = handoff.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError("Private metrics finalizer handoff required")
        receipt_path = handoff / "delivery.json"
        command = [str(python), str(helper), "--finalize", str(context_path), str(receipt_path), "60"]
        if SITE in binding:
            command = [str(python), "-c",
                       "import runpy,site,sys\n"
                       "site.addsitedir(sys.argv.pop(1))\n"
                       "sys.argv.pop(0)\n"
                       "runpy.run_path(sys.argv[0], run_name='__main__')\n",
                       binding[SITE], *command[1:]]
        run_process(
            command,
            cwd=private,
            env={**env, **binding},
            log=private / "metrics-finalize.log",
            timeout=75,
        )
        if receipt_path.is_symlink():
            raise ValueError("Invalid metrics delivery receipt")
        with receipt_path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("Metrics delivery receipt too large")
        receipt = json.loads(raw)
        if receipt.get("run_id") != context["run_id"] or receipt.get(
            "trial_id"
        ) != context.get("trial_id"):
            raise ValueError("Metrics delivery receipt scope mismatch")
        status = _delivery_status(receipt)
        if not status["committed"]:
            gap()
        return status
    except Exception:
        gap()
        return None
