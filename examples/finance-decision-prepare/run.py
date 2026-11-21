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
        check=True,
        capture_output=True,
        text=True,
    )
    value: dict[str, Any] = json.loads(result.stdout)
    return value


def save(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare_request(out: Path) -> None:
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    publication = cli(
        "recipe",
        "create",
        "--directory",
        str(RECIPE),
        "--revision",
        revision,
        "--visibility",
        "private",
        "--wait",
    )
    save(out / "recipe.json", publication)
    asset = publication["asset"]
    if asset["status"] != "ready":
        raise RuntimeError("Recipe publication is not ready; preserve recipe.json")
    runner = cli("runner", "get", "envloop/bash")
    save(out / "runner.json", runner)
    token = uuid.uuid4().hex
    request = {
        "type": "sandbox",
        "request_id": f"cookbook-prepare-{token}",
        "spec": {
            "schema": "envloop.job/v2",
            "type": "sandbox",
            "runner": f"{runner['name']}@{runner['revision']}",
            "recipe": f"{asset['name']}@{asset['manifest_sha256']}",
            "params": {
                "round": 1,
                "quick": True,
                "output_dataset": f"cookbook/finance-decision@{token}",
                "source_revision": "0da053c1825203cb9f2114f9560475effb02d664",
                "publication_timeout_seconds": 600,
                "timeout_seconds": 1300,
                "max_retries": 0,
            },
            "resources": {"cpus": 2, "memory_mb": 4096, "storage_mb": 20480, "gpus": 0},
            "budget": {"max_cost_usd": 1},
        },
    }
    save(out / "request.json", request)


def verify_outputs(out: Path, job_id: str, artifact_roots: list[Path]) -> None:
    def rows(name: str) -> list[dict[str, Any]]:
        matches = [path for root in artifact_roots for path in root.rglob(name)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one artifact file: {name}")
        return [json.loads(line) for line in matches[0].read_text().splitlines()]

    expected = {
        "train/records.jsonl": 605,
        "val/records.jsonl": 275,
        "test/records.jsonl": 275,
        "focus.jsonl": 300,
        "calib.jsonl": 1100,
    }
    selected = {name: rows(name) for name in expected}
    if any(len(selected[name]) != count for name, count in expected.items()):
        raise RuntimeError("Unexpected prepared row counts")
    meta_path = next(
        path for root in artifact_roots for path in root.rglob("train_meta.json")
    )
    meta: list[dict[str, Any]] = json.loads(meta_path.read_text())
    groups = [
        meta,
        *(selected[name] for name in expected if name != "train/records.jsonl"),
    ]
    used: set[str] = set()
    for group in groups:
        cases = {row["base_case_id"] for row in group}
        if len(cases) != len(group) or used & cases:
            raise RuntimeError("Preparation base cases overlap")
        used |= cases
    if {row["id"] for row in meta} != {
        row["id"] for row in selected["train/records.jsonl"]
    }:
        raise RuntimeError("Training metadata does not match prepared records")
    receipt_path = next(
        path for root in artifact_roots for path in root.rglob("dataset-receipt.json")
    )
    dataset = json.loads(receipt_path.read_text())["asset"]
    current = cli("dataset", "get", dataset["uri"])
    save(out / "dataset.json", current)
    asset = current.get("asset", current)
    details = asset.get("details", {})
    if not (
        asset["status"] == "ready"
        and details.get("native_ready") is True
        and details.get("native_registered") is True
        and details.get("tags", {}).get("job_id") == job_id
        and asset["owner"]["project_id"] == os.environ["ENVLOOP_PROJECT_ID"]
    ):
        raise RuntimeError("Dataset readiness, Job tag, or ownership mismatch")
    save(
        out / "verified.json",
        {"dataset": asset["uri"], "rows": expected, "base_cases_disjoint": True},
    )
    print(f"Dataset: {asset['uri']}", flush=True)
    print(
        "Verified: 605 train, 275 val, 275 test, 300 focus, 1100 calibration; disjoint base cases",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/finance-prepare")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the saved request and Job; never start a new run",
    )
    args = parser.parse_args()
    names = (
        "ENVLOOP_BASE_URL",
        "ENVLOOP_API_KEY",
        "ENVLOOP_WORKSPACE_ID",
        "ENVLOOP_PROJECT_ID",
    )
    for name in names:
        if not os.environ.get(name):
            parser.error(f"{name} must be configured")
    out: Path = args.output.resolve()
    connection = {name: os.environ[name] for name in names if name != "ENVLOOP_API_KEY"}
    if args.resume:
        saved = json.loads((out / "connection.json").read_text())
        if saved != connection:
            parser.error("The environment or project differs from this saved run")
    else:
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        os.chmod(out, 0o700)
        save(out / "connection.json", connection)
    auth = cli("auth", "status", "--check")
    if auth.get("check") != "access_confirmed":
        raise RuntimeError("EnvLoop access was not confirmed")
    if not args.resume:
        prepare_request(out)
    submitted_path = out / "submitted.json"
    if submitted_path.exists():
        submitted = json.loads(submitted_path.read_text())
    else:
        submitted = cli(
            "job", "submit", "--type", "sandbox", "--spec", str(out / "request.json")
        )
        save(submitted_path, submitted)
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
        if status in ("succeeded", "completed"):
            break
        if status in ("failed", "cancelled", "canceled", "stopped"):
            raise RuntimeError(
                f"Job {job_id} ended with {status}; inspect el job log {job_id}"
            )
        time.sleep(5)
    else:
        raise TimeoutError(
            f"Job {job_id} is still active; inspect or stop it with el job stop {job_id}"
        )
    save(out / "result.json", cli("job", "result", job_id))
    trials = cli("trial", "list", "--job-id", job_id)
    save(out / "trials.json", trials)
    if len(trials["items"]) != 1:
        raise RuntimeError("Expected one preparation Trial")
    trial_id = trials["items"][0]["trial_id"]
    artifacts = cli(
        "trial", "artifact", "list", "--trial-id", trial_id, "--limit", "100"
    )
    save(out / "artifacts.json", artifacts)
    if not artifacts["items"] or artifacts.get("next_cursor"):
        raise RuntimeError("Expected a complete page of preparation artifacts")
    (out / "artifacts").mkdir(exist_ok=True, mode=0o700)
    artifact_roots: list[Path] = []
    for item in artifacts["items"]:
        # A resumed read keeps previous downloads; the CLI requires a fresh destination.
        target = out / "artifacts" / f"{item['asset_id']}-{uuid.uuid4().hex[:8]}"
        receipt = cli(
            "trial",
            "artifact",
            "download",
            "--ref",
            item["asset_id"],
            "--output",
            str(target),
        )
        save(out / f"download-{item['asset_id']}.json", receipt)
        if receipt.get("verified") is not True:
            raise RuntimeError("Artifact download was not verified")
        artifact_roots.append(target)
    verify_outputs(out, job_id, artifact_roots)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        result = cli("trial", "result", trial_id)
        save(out / "trial-result.json", result)
        if result.get("cleanup", {}).get("status") == "released":
            print("Trial cleanup: released", flush=True)
            break
        time.sleep(5)
    else:
        raise RuntimeError("Trial resource release has not been confirmed")
    print(f"Outputs: {out / 'artifacts'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        # el reports safe API errors on stderr; never print the environment or credentials.
        raise SystemExit(
            error.stderr or f"el exited with status {error.returncode}"
        ) from None
