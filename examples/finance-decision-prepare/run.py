"""Publish the Recipe, run one quick Sandbox Job, and download its outputs."""

import argparse
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "envloop_cookbook/recipes/finance-decision-prepare"


def cli(*args: str) -> dict[str, Any]:
    result = subprocess.run(
        [os.environ.get("EL", "el"), *args, "--json"],
        check=True, capture_output=True, text=True,
    )
    value: dict[str, Any] = json.loads(result.stdout)
    return value


def save(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/finance-prepare")
    args = parser.parse_args()
    for name in ("ENVLOOP_BASE_URL", "ENVLOOP_API_KEY", "ENVLOOP_WORKSPACE_ID", "ENVLOOP_PROJECT_ID"):
        if not os.environ.get(name):
            parser.error(f"{name} must be configured")
    out: Path = args.output.resolve()
    # A fresh directory starts a new run. Keep receipts private and preserve failed runs.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(out, 0o700)
    auth = cli("auth", "status", "--check")
    if auth.get("check") != "access_confirmed":
        raise RuntimeError("EnvLoop access was not confirmed")
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    publication = cli("recipe", "create", "--directory", str(RECIPE), "--revision", revision,
                      "--visibility", "private", "--wait")
    save(out / "recipe.json", publication)
    asset = publication["asset"]
    if asset["status"] != "ready":
        raise RuntimeError("Recipe publication is not ready; preserve recipe.json")
    runner = cli("runner", "get", "envloop/bash")
    save(out / "runner.json", runner)
    token = uuid.uuid4().hex
    request = {
        "type": "sandbox", "request_id": f"cookbook-prepare-{token}",
        "spec": {
            "schema": "envloop.job/v2", "type": "sandbox",
            "runner": runner["ref"], "recipe": asset["uri"],
            "params": {"round": 1, "quick": True,
                       "output_dataset": f"cookbook/finance-decision@{token}",
                       "source_revision": "0da053c1825203cb9f2114f9560475effb02d664",
                       "publication_timeout_seconds": 600, "timeout_seconds": 1300,
                       "max_retries": 0},
            "resources": {"cpus": 2, "memory_mb": 4096, "storage_mb": 20480, "gpus": 0},
            "budget": {"max_cost_usd": 1},
        },
    }
    save(out / "request.json", request)
    submitted = cli("job", "submit", "--type", "sandbox", "--spec", str(out / "request.json"))
    save(out / "submitted.json", submitted)
    job_id = submitted["job_id"]
    print(f"Job: {job_id}", flush=True)
    deadline = time.monotonic() + 1500
    previous = None
    while time.monotonic() < deadline:
        job = cli("job", "get", job_id)
        save(out / "job.json", job)
        status = job["status"]
        if status != previous:
            print(f"Status: {status}", flush=True)
            previous = status
        if status == "succeeded":
            break
        if status in ("failed", "cancelled", "canceled", "stopped"):
            raise RuntimeError(f"Job {job_id} ended with {status}; inspect el job log {job_id}")
        time.sleep(5)
    else:
        raise TimeoutError(f"Job {job_id} is still active; inspect or stop it with el job stop {job_id}")
    save(out / "result.json", cli("job", "result", job_id))
    trials = cli("trial", "list", "--job-id", job_id)
    save(out / "trials.json", trials)
    if len(trials["items"]) != 1:
        raise RuntimeError("Expected one preparation Trial")
    trial_id = trials["items"][0]["trial_id"]
    save(out / "download.json", cli("trial", "artifact", "download", trial_id,
                                    "--output", str(out / "artifacts")))
    print(f"Outputs: {out / 'artifacts'}", flush=True)
    print(f"Inspect the Dataset receipt, row counts, and resource cleanup before accepting this run.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        # el reports safe API errors on stderr; never print the environment or credentials.
        raise SystemExit(error.stderr or f"el exited with status {error.returncode}") from None
