"""Private credentials and process supervision for native evaluation runtimes."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .handoff import Handoff

SECRET_NAME = re.compile("API_KEY|AUTH_TOKEN|OAUTH|ACCESS_KEY|SECRET|PASSWORD|TOKEN")
MODEL_NAMES = {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"}

def private_grant() -> dict[str, str]:
    """Validate the platform's private, simple KEY=VALUE model grant."""
    raw = os.environ.get("ENVLOOP_MODEL_ENV_FILE")
    result: dict[str, str] = {}
    if raw:
        path = Path(raw)
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
            raise RuntimeError("MODEL_CREDENTIAL_INVALID")
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            if not separator or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
                raise RuntimeError("MODEL_CREDENTIAL_INVALID")
            if name in result and result[name] != value:
                raise RuntimeError("MODEL_CREDENTIAL_INVALID")
            result[name] = value
    return result


def model_environment() -> dict[str, str]:
    """Read standard protocol fields for the fixed Computer Use runtime."""
    result = {name: os.environ[name] for name in MODEL_NAMES if name in os.environ}
    for name, value in private_grant().items():
        if name in MODEL_NAMES:
            if name in result and result[name] != value:
                raise RuntimeError("MODEL_CREDENTIAL_INVALID")
            result[name] = value
    return result


def redactions(connection: dict[str, Any]) -> list[bytes]:
    values = {v for k, v in os.environ.items() if SECRET_NAME.search(k)}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and SECRET_NAME.search(key.upper()):
                    values.add(item)
                else:
                    walk(item)

    walk(connection)
    raw = {value.encode() for value in values if value}
    raw |= {b"********" + value[-4:] for value in raw}
    return sorted(raw, key=len, reverse=True)

def native_environment(handoff: Handoff) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not SECRET_NAME.search(key)
        and not key.startswith(
            (
                "MODEL_",
                "ANTHROPIC_",
                "OPENAI_",
                "CODEX_",
                "ENVLOOP_SANDBOX_",
                "ENVLOOP_MODEL_ENV_FILE",
                "CLAUDE_CONFIG",
                "ENVLOOP_TASK_",
                "ENVLOOP_REGRADE_",
            )
        )
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(handoff.root)
    env["HOME"] = str(handoff.output / ".home")
    Path(env["HOME"]).mkdir(mode=0o700, exist_ok=True)
    return env

def run_native(
    command: list[str], env: dict[str, str], redact: list[bytes], timeout: float = 86400
) -> int:
    """Own a native process group; cancellation/timeout cannot leave its descendants running."""
    from ..utils.process import ProcessFailure, run_process

    public_log = Path(env.get("ENVLOOP_OUTPUT_DIR", str(Path(env["HOME"]).parent))) / "harbor-native.log"
    # Raw native output is never placed among publishable artifacts, including
    # while running or if the Recipe is killed before its finally block executes.
    with tempfile.TemporaryDirectory(prefix="envloop-native-private-") as directory:
        log = Path(directory) / "native.log"
        # SDK/Agent credentials and caches must never enter the output directory.
        home = Path(directory) / "home"
        home.mkdir(mode=0o700)
        private_env = env | {"HOME": str(home)}
        try:
            run_process(
                command, cwd=home, env=private_env, log=log, timeout=timeout
            )
        except ProcessFailure as error:
            return (
                error.exit_code
                if error.exit_code is not None and error.exit_code > 0
                else 1
            )
        finally:
            if log.exists():
                raw = log.read_bytes()
                for value in redact:
                    raw = raw.replace(value, b"[REDACTED]")
                public_log.write_bytes(raw)
                sys.stdout.buffer.write(raw)
                sys.stdout.buffer.flush()
    return 0

def wait_for_docker() -> None:
    budget = os.environ.get("ENVLOOP_DOCKER_WAIT_SEC", "120")
    if not re.fullmatch("[1-9][0-9]{0,2}", budget):
        raise RuntimeError("DOCKER_UNAVAILABLE")
    deadline = time.monotonic() + int(budget)
    while True:
        try:
            if (
                subprocess.run(
                    ["docker", "info"], capture_output=True, timeout=30, check=False
                ).returncode
                == 0
            ):
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("DOCKER_UNAVAILABLE")
        time.sleep(1)
