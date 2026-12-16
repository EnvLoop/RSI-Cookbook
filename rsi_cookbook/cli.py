"""Reusable EnvLoop CLI wrapper for Job submission, polling, and cleanup confirmation."""

from collections.abc import Iterator, Mapping
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

SUCCEEDED_STATUSES: frozenset[str] = frozenset({"succeeded", "completed"})
TERMINAL_STATUSES: frozenset[str] = SUCCEEDED_STATUSES | frozenset({"failed", "cancelled"})
ENVLOOP_SCOPE_FIELDS: tuple[str, ...] = ("BASE_URL", "API_KEY", "WORKSPACE_ID", "PROJECT_ID")
_PROD_API_ORIGIN = "https://api.envloop.ai"
_ERROR_CODE_RE = re.compile(r"^Error: ([A-Z][A-Z0-9_]+)$", re.MULTILINE)


class ElCommandError(RuntimeError):
    """Raised when an `el` CLI invocation fails without a recoverable terminal Job payload."""


def resolve_envloop_env(
    env_name: str | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    cli_home: Path | str | None = None,
    require_prod_origin: bool = False,
) -> dict[str, str]:
    """Resolve EnvLoop credentials with atomic fallback from `ENVLOOP_<ENV>_*` to generic `ENVLOOP_*`.

    When `env_name` is `"active"` or `None`, reads generic `ENVLOOP_*` directly.
    When `env_name` is a named environment (such as `"local"`, `"staging"`, or `"prod"`):
    - If all four `ENVLOOP_<ENV>_*` variables are set, projects them onto `ENVLOOP_*`.
    - If none of the four scoped variables are set, falls back to generic `ENVLOOP_*`.
    - If only a subset of scoped variables are set, raises `ValueError` to prevent mixing
      credentials across environments.
    """
    merged = dict(os.environ if base_env is None else base_env)
    normalized = (env_name or "active").strip().lower()
    if normalized != "active":
        prefix = f"ENVLOOP_{normalized.upper()}_"
        scoped = {field: merged.get(f"{prefix}{field}", "") for field in ENVLOOP_SCOPE_FIELDS}
        present = [field for field, value in scoped.items() if value]
        if len(present) == len(ENVLOOP_SCOPE_FIELDS):
            for field, value in scoped.items():
                merged[f"ENVLOOP_{field}"] = value
        elif present:
            missing = [f"{prefix}{field}" for field in ENVLOOP_SCOPE_FIELDS if not scoped[field]]
            raise ValueError(f"Missing {', '.join(missing)}")
        else:
            for field in ENVLOOP_SCOPE_FIELDS:
                if not merged.get(f"ENVLOOP_{field}"):
                    raise ValueError(f"Missing {prefix}{field} (or generic ENVLOOP_{field})")
    else:
        for field in ENVLOOP_SCOPE_FIELDS:
            if not merged.get(f"ENVLOOP_{field}"):
                raise ValueError(f"Missing ENVLOOP_{field}")
    if require_prod_origin and normalized == "prod":
        if merged["ENVLOOP_BASE_URL"].rstrip("/") != _PROD_API_ORIGIN:
            raise ValueError(f"Expected the production API origin ({_PROD_API_ORIGIN})")
    if cli_home is not None:
        merged["ENVLOOP_HOME"] = str(cli_home)
    return merged


def write_json_atomic(path: Path, value: object) -> None:
    """Atomically write strict JSON (rejecting NaN and Infinity) to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class ElRunner:
    """Thin wrapper around the public `el` CLI using an isolated `ENVLOOP_HOME`."""

    def __init__(
        self,
        *,
        cli: str = "el",
        env: Mapping[str, str] | None = None,
        cli_home: Path | None = None,
        default_timeout_sec: float = 180.0,
    ) -> None:
        self.cli = cli
        merged = dict(os.environ if env is None else env)
        if cli_home is not None:
            merged["ENVLOOP_HOME"] = str(cli_home)
        self.env: dict[str, str] = merged
        self.default_timeout_sec = default_timeout_sec

    def run(self, *arguments: str, timeout_sec: float | None = None) -> dict[str, Any]:
        """Run `el <arguments> --json` and return the parsed JSON object."""
        effective_timeout = self.default_timeout_sec if timeout_sec is None else timeout_sec
        result = subprocess.run(
            [self.cli, *arguments, "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=self.env,
            timeout=effective_timeout,
            check=False,
        )
        parsed: Any = None
        if result.stdout:
            try:
                parsed = json.loads(result.stdout)
            except json.JSONDecodeError:
                parsed = None
        if result.returncode != 0:
            if (
                len(arguments) >= 3
                and arguments[:2] == ("job", "get")
                and isinstance(parsed, dict)
                and parsed.get("job_id") == arguments[2]
                and parsed.get("status") in TERMINAL_STATUSES
            ):
                return parsed
            match = _ERROR_CODE_RE.search(result.stderr)
            detail = f" ({match.group(1)})" if match else ""
            prefix = " ".join(arguments[:2]) if arguments else "el"
            raise ElCommandError(f"el {prefix} exited with {result.returncode}{detail}")
        if not isinstance(parsed, dict):
            prefix = " ".join(arguments[:2]) if arguments else "el"
            raise ElCommandError(f"el {prefix} returned a non-object JSON payload")
        return parsed

    def pages(self, *arguments: str) -> Iterator[dict[str, Any]]:
        """Iterate over cursor-paginated `items` from an `el ... list` command."""
        cursor_args: tuple[str, ...] = ()
        while True:
            payload = self.run(*arguments, *cursor_args)
            items = payload.get("items")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        yield item
            next_cursor = payload.get("next_cursor")
            if not payload.get("has_more", bool(next_cursor)) or not isinstance(next_cursor, str) or not next_cursor:
                return
            cursor_args = ("--cursor", next_cursor)

    def confirm_access(self) -> dict[str, Any]:
        """Verify project API access via `el auth status --check --json`."""
        receipt = self.run("auth", "status", "--check")
        if receipt.get("check") != "access_confirmed":
            raise ElCommandError("Project API authentication check did not confirm access")
        return receipt

    def find_job(self, job_type: str, request_id: str) -> str | None:
        """Locate an existing Job by `request_id` for idempotent retry recovery."""
        for job in self.pages("job", "list", "--type", job_type):
            if job.get("request_id") == request_id:
                job_id = job.get("job_id")
                if isinstance(job_id, str) and job_id:
                    return job_id
        return None

    def wait_job(
        self,
        job_id: str,
        timeout_sec: float,
        *,
        require_training_cleanup: bool = False,
        poll_interval_sec: float = 5.0,
    ) -> dict[str, Any]:
        """Poll `el job get` until terminal (and optionally `training.cleanup_confirmed`)."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            job = self.run("job", "get", job_id, timeout_sec=60.0)
            status = job.get("status")
            training = job.get("training")
            cleanup_ok = not require_training_cleanup or (
                isinstance(training, dict) and training.get("cleanup_confirmed") is True
            )
            if isinstance(status, str) and status in TERMINAL_STATUSES and cleanup_ok:
                return job
            time.sleep(poll_interval_sec)
        raise TimeoutError(f"Job {job_id} did not reach expected terminal state within {timeout_sec}s")

    def wait_inference_ready(
        self,
        job_id: str,
        timeout_sec: float,
        *,
        poll_interval_sec: float = 5.0,
    ) -> dict[str, Any]:
        """Poll `el job get` until `inference.service_status == 'READY'` or fail if terminal."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            job = self.run("job", "get", job_id, timeout_sec=60.0)
            status = job.get("status")
            inference = job.get("inference")
            service_status = inference.get("service_status") if isinstance(inference, dict) else None
            if service_status == "READY" and status not in TERMINAL_STATUSES and isinstance(inference, dict):
                return inference
            if isinstance(status, str) and status in TERMINAL_STATUSES:
                raise RuntimeError(f"Inference Job {job_id} terminated early with status={status}")
            time.sleep(poll_interval_sec)
        raise TimeoutError(f"Inference Job {job_id} did not become READY within {timeout_sec}s")

    def stop_and_confirm_release(
        self,
        job_id: str,
        job_type: str,
        *,
        timeout_sec: float = 600.0,
        poll_interval_sec: float = 5.0,
    ) -> dict[str, Any]:
        """Stop a non-terminal Job and wait until platform resource release is confirmed."""
        current = self.run("job", "get", job_id, timeout_sec=60.0)
        if current.get("status") not in TERMINAL_STATUSES:
            self.run("job", "stop", job_id, timeout_sec=60.0)
        if job_type == "train":
            return self.wait_job(job_id, timeout_sec, require_training_cleanup=True, poll_interval_sec=poll_interval_sec)
        if job_type == "inference":
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                job = self.run("job", "get", job_id, timeout_sec=60.0)
                detail = job.get("inference")
                replicas = detail.get("replicas") if isinstance(detail, dict) else None
                if (
                    job.get("status") in TERMINAL_STATUSES
                    and isinstance(detail, dict)
                    and detail.get("service_status") == "DELETED"
                    and detail.get("cleanup_confirmed") is True
                    and isinstance(replicas, dict)
                    and replicas.get("active") == 0
                    and replicas.get("ready") == 0
                ):
                    return job
                time.sleep(poll_interval_sec)
            raise TimeoutError(f"Inference release not confirmed for Job {job_id} within {timeout_sec}s")
        return self.wait_job(job_id, timeout_sec, poll_interval_sec=poll_interval_sec)
