"""Reusable EnvLoop CLI wrapper for Job submission, polling, and cleanup confirmation."""

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

SUCCEEDED_STATUSES: frozenset[str] = frozenset({"succeeded", "completed"})
TERMINAL_STATUSES: frozenset[str] = SUCCEEDED_STATUSES | frozenset({"failed", "cancelled"})
ENVLOOP_SCOPE_FIELDS: tuple[str, ...] = ("BASE_URL", "API_KEY", "WORKSPACE_ID", "PROJECT_ID")
_PROD_API_ORIGIN = "https://api.envloop.ai"
_ERROR_CODE_RE = re.compile(r"^Error: ([A-Z][A-Z0-9_]+)$", re.MULTILINE)
_HTTP_STATUS_RE = re.compile(r"^\s*HTTP ([1-5][0-9]{2})(?:,|\s*$)", re.MULTILINE)
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class ElCommandError(RuntimeError):
    """Raised when an `el` CLI invocation fails without a recoverable terminal Job payload."""

    def __init__(
        self, message: str, *, code: str | None = None, status_code: int | None = None, stderr: str = ""
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.stderr = stderr

    @property
    def retryable(self) -> bool:
        """Whether a read may be retried without masking a permanent rejection."""
        if self.status_code is not None:
            return self.status_code in _TRANSIENT_HTTP_STATUSES
        return self.code in {"NETWORK_ERROR", "CLI_TIMEOUT"}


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
        prefix = " ".join(arguments[:2]) if arguments else "el"
        try:
            result = subprocess.run(
                [self.cli, *arguments, "--json"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=self.env,
                timeout=effective_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            stderr = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr or ""
            raise ElCommandError(
                f"el {prefix} timed out after {effective_timeout}s", code="CLI_TIMEOUT",
                stderr=self._redact_error(stderr),
            ) from None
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
            stderr = self._redact_error(result.stderr)
            match = _ERROR_CODE_RE.search(stderr)
            code = match.group(1) if match else None
            status_match = _HTTP_STATUS_RE.search(stderr)
            status_code = int(status_match.group(1)) if status_match else None
            metadata = [code] if code else []
            if status_code is not None:
                metadata.append(f"HTTP {status_code}")
            detail = f" ({', '.join(metadata)})" if metadata else ""
            raise ElCommandError(
                f"el {prefix} exited with {result.returncode}{detail}", code=code, status_code=status_code, stderr=stderr
            )
        if not isinstance(parsed, dict):
            raise ElCommandError(
                f"el {prefix} returned a non-object JSON payload", stderr=self._redact_error(result.stderr)
            )
        return parsed

    def _redact_error(self, stderr: str) -> str:
        text = _ANSI_RE.sub("", stderr)
        secrets = sorted(
            (value for name, value in self.env.items() if len(value) >= 8
             and any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))),
            key=len, reverse=True,
        )
        for secret in secrets:
            text = text.replace(secret, "<redacted>")
        text = re.sub(r"(?i)\bBearer\s+[^\s\"']+", "Bearer <redacted>", text)
        text = re.sub(r"https?://[^\s<>\"']+", "<redacted-url>", text)
        return text[:16000]

    def _read_job(self, job_id: str, deadline: float) -> dict[str, Any]:
        """Retry transient Job reads at most four times within the caller's deadline."""
        for attempt in range(4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Job {job_id} status query exceeded the polling deadline")
            try:
                return self.run("job", "get", job_id, timeout_sec=min(60.0, remaining))
            except ElCommandError as error:
                if not error.retryable or attempt == 3:
                    raise
            time.sleep(min(2.0 ** attempt, max(0.0, deadline - time.monotonic())))
        raise AssertionError("Job query retry limit was not enforced")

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
            job = self._read_job(job_id, deadline)
            status = job.get("status")
            training = job.get("training")
            cleanup_ok = not require_training_cleanup or (
                isinstance(training, dict) and training.get("cleanup_confirmed") is True
            )
            if isinstance(status, str) and status in TERMINAL_STATUSES and cleanup_ok:
                return job
            time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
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
            job = self._read_job(job_id, deadline)
            status = job.get("status")
            inference = job.get("inference")
            service_status = inference.get("service_status") if isinstance(inference, dict) else None
            if service_status == "READY" and status not in TERMINAL_STATUSES and isinstance(inference, dict):
                return inference
            if isinstance(status, str) and status in TERMINAL_STATUSES:
                raise RuntimeError(f"Inference Job {job_id} terminated early with status={status}")
            time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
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
        deadline = time.monotonic() + timeout_sec
        current = self._read_job(job_id, deadline)
        if current.get("status") not in TERMINAL_STATUSES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Job {job_id} stop exceeded the cleanup deadline")
            self.run("job", "stop", job_id, timeout_sec=min(60.0, remaining))
        if job_type == "train":
            return self.wait_job(
                job_id, max(0.0, deadline - time.monotonic()),
                require_training_cleanup=True, poll_interval_sec=poll_interval_sec,
            )
        if job_type == "inference":
            while time.monotonic() < deadline:
                job = self._read_job(job_id, deadline)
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
                time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
            raise TimeoutError(f"Inference release not confirmed for Job {job_id} within {timeout_sec}s")
        return self.wait_job(
            job_id, max(0.0, deadline - time.monotonic()), poll_interval_sec=poll_interval_sec
        )
