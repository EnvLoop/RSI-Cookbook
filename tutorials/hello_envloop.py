"""Run a minimal Sandbox Hello World Job through the EnvLoop Python SDK."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from envloop import Client
from envloop.http import RemoteError

TUTORIALS_DIR = Path(__file__).resolve().parent
RECIPE_DIR = TUTORIALS_DIR / "sandbox_hello_world"
DEFAULT_RECIPE_NAME = "cookbook/sandbox-hello-world"
DEFAULT_RUNNER = "envloop/bash"
DEFAULT_MESSAGE = "Hello from EnvLoop sandbox!"
NOT_FOUND_CODES = frozenset({"ASSET_NOT_FOUND", "RECIPE_NOT_FOUND", "RESOURCE_NOT_FOUND", "NOT_FOUND"})


def build_request(
    *,
    runner: str,
    recipe: str,
    message: str,
    max_cost_usd: float,
    request_id: str,
    provider: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": request_id,
        "spec": {
            "schema": "envloop.job/v2",
            "type": "sandbox",
            "name": "hello-envloop",
            "runner": runner,
            "recipe": recipe,
            "params": {"message": message},
            "budget": {"max_cost_usd": max_cost_usd},
        },
    }
    if provider is not None:
        body["provider"] = provider
    return body


def _recipe_pin(envelope: dict[str, Any]) -> str:
    asset = envelope.get("asset")
    if not isinstance(asset, dict) or asset.get("status") != "ready":
        raise RuntimeError(f"Recipe is not ready: {envelope}")
    details = asset.get("details")
    detail_digest = details.get("manifest_sha256") if isinstance(details, dict) else None
    digest = asset.get("manifest_sha256") or detail_digest or asset.get("version")
    name = asset.get("name")
    if not isinstance(name, str) or not isinstance(digest, str) or not digest:
        raise RuntimeError(f"Recipe record is missing name or digest: {asset}")
    return f"{name}@{digest}"


def _git_head_commit(directory: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def ensure_recipe(client: Any, explicit_recipe: str | None) -> str:
    if explicit_recipe is not None:
        return _recipe_pin(client.recipes.get(explicit_recipe))
    try:
        return _recipe_pin(client.recipes.get(DEFAULT_RECIPE_NAME))
    except RemoteError as error:
        if error.status_code != 404 and error.code not in NOT_FOUND_CODES:
            raise
    commit = _git_head_commit(RECIPE_DIR)
    published = client.recipes.create(
        directory=RECIPE_DIR,
        revision=commit,
        visibility="private",
        wait=True,
        timeout=300,
    )
    return _recipe_pin(published)


def collect_runtime_lines(client: Any, job_id: str, *, wait_seconds: float = 15.0) -> list[str]:
    deadline = time.monotonic() + wait_seconds
    while True:
        lines: list[str] = []
        cursor: str | None = None
        while True:
            page = client.jobs.logs(job_id, source="runtime", cursor=cursor, limit=200)
            for item in page.get("items", []):
                content = item.get("content")
                if isinstance(content, str):
                    lines.append(content.rstrip("\r\n"))
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not isinstance(cursor, str):
                break
        if lines or time.monotonic() >= deadline:
            return lines
        time.sleep(1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--message",
        default=DEFAULT_MESSAGE,
        help="Message echoed inside the Sandbox and printed locally.",
    )
    parser.add_argument(
        "--runner",
        default=DEFAULT_RUNNER,
        help="Published Bash Runner selector (default: envloop/bash).",
    )
    parser.add_argument(
        "--recipe",
        default=None,
        help="Existing Sandbox Recipe selector; defaults to cookbook/sandbox-hello-world (auto-published if absent).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional platform-enabled Sandbox provider override.",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=0.5,
        help="USD spend cap for the Sandbox Job (default: 0.5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for Job completion and resource cleanup (default: 300).",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the canonical envloop.job/v2 request JSON offline without calling the API.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.message.strip():
        raise ValueError("--message must be a non-empty string")
    request_id = f"hello-envloop-{uuid4().hex[:16]}"

    if args.plan:
        preview = build_request(
            runner=args.runner,
            recipe=args.recipe or DEFAULT_RECIPE_NAME,
            message=args.message,
            max_cost_usd=args.max_cost_usd,
            request_id=request_id,
            provider=args.provider,
        )
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        return

    with Client.remote() as client:
        recipe_ref = ensure_recipe(client, args.recipe)
        request = build_request(
            runner=args.runner,
            recipe=recipe_ref,
            message=args.message,
            max_cost_usd=args.max_cost_usd,
            request_id=request_id,
            provider=args.provider,
        )
        resolved = client.jobs.resolve({"spec": request["spec"]})
        frozen_runner = resolved["spec"]["runner"]

        receipt = client.jobs.submit_spec(request)
        job_id = str(receipt["job_id"])
        print(f"Submitted Sandbox Job: {job_id} (runner={frozen_runner}, recipe={recipe_ref})", flush=True)

        final_job = client.jobs.wait(job_id, timeout=args.timeout, cleanup=True)
        status = str(final_job.get("status"))
        lines = collect_runtime_lines(client, job_id)
        result = client.jobs.result(job_id)

    for line in lines:
        print(line)

    if status not in {"completed", "succeeded"}:
        raise RuntimeError(f"Sandbox Job {job_id} ended with status={status}: {result}")
    if not any(args.message in line for line in lines):
        raise RuntimeError(
            f"Sandbox Job {job_id} completed ({status}), but runtime logs did not contain {args.message!r}: {lines}"
        )

    print(f"Sandbox Job {job_id} succeeded (status={status}, cleanup=confirmed).")


if __name__ == "__main__":
    main()
