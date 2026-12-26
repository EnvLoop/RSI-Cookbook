"""Job polling retries only transient failures and preserves cleanup evidence."""

import json
import subprocess

import pytest
from rsi_cookbook import cli


@pytest.fixture
def clock(monkeypatch):
    elapsed = [0.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds))
    return elapsed


def responses(monkeypatch, *results):
    pending = iter(results)
    calls = []

    def invoke(arguments, **options):
        calls.append((arguments, options))
        result = next(pending)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(cli.subprocess, "run", invoke)
    return calls


def failure(code="SOURCE_UNAVAILABLE", status=503):
    metadata = f"\n  HTTP {status}, request_id synthetic-request" if status is not None else ""
    return subprocess.CompletedProcess([], 1, "", f"Error: {code}\n  private detail must stay private{metadata}\n")


def success(payload, returncode=0):
    return subprocess.CompletedProcess([], returncode, json.dumps(payload), "")


@pytest.mark.parametrize("failed", [failure(status=429), failure(status=500), failure(status=502),
                                   failure(status=503), failure(status=504), failure("NETWORK_ERROR", None),
                                   subprocess.TimeoutExpired(["el", "job", "get"], 60)])
def test_training_poll_recovers_transient_failure(monkeypatch, clock, failed):
    terminal = {"job_id": "job_synthetic", "status": "completed", "training": {"cleanup_confirmed": True}}
    calls = responses(monkeypatch, failed, success(terminal))

    assert cli.ElRunner(env={}).wait_job("job_synthetic", 120, require_training_cleanup=True) == terminal
    assert clock[0] == 1
    assert len(calls) == 2
    assert all(arguments[1:3] == ["job", "get"] for arguments, _ in calls)


@pytest.mark.parametrize("failed", [failure("UNAUTHORIZED", 401), failure("PERMISSION_DENIED", 403),
                                   failure("VALIDATION_ERROR", 422), failure("JOB_NOT_FOUND", 404),
                                   failure("UNKNOWN_FAILURE", None),
                                   subprocess.CompletedProcess([], 1, "", "unclassified failure")])
def test_permanent_or_unknown_failure_is_not_retried(monkeypatch, clock, failed):
    calls = responses(monkeypatch, failed)

    with pytest.raises(cli.ElCommandError) as caught:
        cli.ElRunner(env={}).wait_job("job_synthetic", 120)
    assert "private detail" not in str(caught.value)
    assert len(calls) == 1
    assert clock[0] == 0


def test_error_keeps_safe_diagnostics(monkeypatch):
    responses(monkeypatch, failure(status=503))
    with pytest.raises(cli.ElCommandError) as caught:
        cli.ElRunner(env={}).run("job", "get", "job_synthetic")
    assert caught.value.code == "SOURCE_UNAVAILABLE"
    assert caught.value.status_code == 503
    assert str(caught.value) == "el job get exited with 1 (SOURCE_UNAVAILABLE, HTTP 503)"


def test_diagnostics_strip_credentials_signed_urls_and_ansi(monkeypatch):
    secret = "synthetic-api-key-value"
    stderr = f"\x1b[31mError: SOURCE_UNAVAILABLE\x1b[0m\n  Bearer {secret}\n  https://example.invalid/file?signature=private\n  HTTP 503\n"
    responses(monkeypatch, subprocess.CompletedProcess([], 1, "", stderr))
    with pytest.raises(cli.ElCommandError) as caught:
        cli.ElRunner(env={"ENVLOOP_API_KEY": secret}).run("job", "get", "job_synthetic")
    assert caught.value.code == "SOURCE_UNAVAILABLE"
    assert caught.value.status_code == 503
    assert secret not in caught.value.stderr
    assert "signature" not in caught.value.stderr
    assert "\x1b" not in caught.value.stderr


def test_persistent_failure_has_bounded_attempts(monkeypatch, clock):
    calls = responses(monkeypatch, *[failure() for _ in range(4)])
    with pytest.raises(cli.ElCommandError):
        cli.ElRunner(env={}).wait_job("job_synthetic", 120)
    assert len(calls) == 4
    assert clock[0] == 7


def test_retry_respects_whole_polling_deadline(monkeypatch, clock):
    calls = responses(monkeypatch, failure(), failure())
    with pytest.raises(TimeoutError, match="polling deadline"):
        cli.ElRunner(env={}).wait_job("job_synthetic", 2)
    assert len(calls) == 2
    assert clock[0] == 2
    assert [options["timeout"] for _, options in calls] == [2, 1]


def test_cleanup_must_still_be_confirmed_after_retry(monkeypatch, clock):
    calls = responses(monkeypatch, failure(), success({"status": "completed", "training": {"cleanup_confirmed": False}}))
    with pytest.raises(TimeoutError):
        cli.ElRunner(env={}).wait_job("job_synthetic", 2, require_training_cleanup=True)
    assert len(calls) == 2
    assert clock[0] == 2


def test_inference_readiness_recovers_transient_failure(monkeypatch, clock):
    service = {"service_status": "READY"}
    responses(monkeypatch, failure(), success({"status": "running", "inference": service}))
    assert cli.ElRunner(env={}).wait_inference_ready("job_synthetic", 120) == service


def test_nonzero_terminal_payload_remains_authoritative(monkeypatch, clock):
    terminal = {"job_id": "job_synthetic", "status": "failed", "training": {"cleanup_confirmed": True}}
    calls = responses(monkeypatch, success(terminal, returncode=1))
    assert cli.ElRunner(env={}).wait_job("job_synthetic", 120, require_training_cleanup=True) == terminal
    assert len(calls) == 1


def test_malformed_success_is_not_retried(monkeypatch, clock):
    calls = responses(monkeypatch, subprocess.CompletedProcess([], 0, "not json", ""))
    with pytest.raises(cli.ElCommandError, match="non-object JSON"):
        cli.ElRunner(env={}).wait_job("job_synthetic", 120)
    assert len(calls) == 1


def test_submit_is_never_retried(monkeypatch, clock):
    calls = responses(monkeypatch, failure())
    with pytest.raises(cli.ElCommandError):
        cli.ElRunner(env={}).run("job", "submit", "--type", "train", "--spec", "synthetic.json")
    assert len(calls) == 1


def test_release_query_retries_without_restarting_service(monkeypatch, clock):
    terminal = {"job_id": "job_synthetic", "status": "cancelled", "inference": {
        "service_status": "DELETED", "cleanup_confirmed": True, "replicas": {"active": 0, "ready": 0}}}
    calls = responses(monkeypatch, failure(), success(terminal), failure(), success(terminal))
    assert cli.ElRunner(env={}).stop_and_confirm_release("job_synthetic", "inference") == terminal
    assert all(arguments[1:3] == ["job", "get"] for arguments, _ in calls)
