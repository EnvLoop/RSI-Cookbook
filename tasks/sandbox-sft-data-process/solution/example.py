"""Prepare a pinned Sandbox request or check the downloaded data and summary."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

LOCAL_ENV = Path(__file__).resolve().parents[1] / "environment"
ENV_DIR = Path(os.environ["RSI_ENV_DIR"]) if "RSI_ENV_DIR" in os.environ else LOCAL_ENV
IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
PIN = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]+")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(output: Path, namespace: str, version: str, runner: str, recipe: str, recipe_commit: str,
            *, judge: bool = False) -> None:
    if any(not IDENTITY.fullmatch(value) or ".." in value for value in (namespace, version)):
        raise ValueError("Use a valid Dataset namespace and version")
    for selector, length in ((runner, 40), (recipe, 64)):
        if not PIN.fullmatch(selector) or len(selector.rsplit("@", 1)[-1]) != length:
            raise ValueError("Use the published Runner commit and the published Recipe digest")
    if not re.fullmatch(r"[0-9a-f]{40}", recipe_commit):
        raise ValueError("Use the published Recipe's full source commit")
    fixture = "judge-records.jsonl" if judge else "records.jsonl"
    git_probe = subprocess.run(
        ["git", "-C", str(ENV_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_probe.returncode == 0 and git_probe.stdout.strip():
        commit = git_probe.stdout.strip()
        show_probe = subprocess.run(
            ["git", "-C", str(ENV_DIR), "show", f"{commit}:./{fixture}"],
            capture_output=True,
            check=False,
        )
        raw = show_probe.stdout if show_probe.returncode == 0 else (ENV_DIR / fixture).read_bytes()
    else:
        commit = "0" * 40
        raw = (ENV_DIR / fixture).read_bytes()
    pipeline = json.loads((ENV_DIR / "pipeline.json").read_text(encoding="utf-8"))
    if judge:
        pipeline["filters"].append("envloop/llm-judge")
        pipeline["on_init_error"] = "fail"
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = "train/records.jsonl"
    files = output / "input"
    (files / path).parent.mkdir(parents=True)
    (files / path).write_bytes(raw)
    write_json(output / "dataset.json", {
        "schema": "envloop.dataset-records/v3",
        "dataset": {"namespace": namespace, "name": "sft-demo-raw", "version": version, "type": "record"},
        "format": "jsonl", "config": "default", "splits": {"train": path},
        "files": [{"path": path, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}],
        "source": {"repository": "https://github.com/EnvLoop/RSI-Cookbook", "commit": commit},
    })
    write_json(output / "request.json", {
        "request_id": f"sft-data-process-{version}",
        "spec": {
            "schema": "envloop.job/v2", "type": "sandbox", "runner": runner, "recipe": recipe,
            "inputs": {"source_dataset": {
                "uri": f"envloop://datasets/{namespace}/sft-demo-raw@{version}",
                "config": "default", "split": "train",
            }},
            "params": {
                "pipeline": pipeline,
                "output_dataset": f"{namespace}/sft-demo-clean@{version}",
                "recipe_source_commit": recipe_commit,
                "workers": 2, "shard_bytes": 256, "timeout_seconds": 600,
            },
            "resources": {"cpus": 2, "memory_mb": 4096, "storage_mb": 20480, "gpus": 0},
            "budget": {"max_cost_usd": 1},
        },
    })


def verify(summary_path: Path, records_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_reasons = {
        "envloop/validate-format:invalid_role": 1,
        "envloop/validate-tool-calls:invalid_tool_call": 1,
        "envloop/validate-completeness:missing_final_answer": 1,
    }
    if (
        summary.get("status") != "succeeded"
        or [summary.get(key) for key in ("read", "accepted", "rejected", "errors")] != [6, 3, 3, 0]
        or summary.get("reject_reasons") != expected_reasons
    ):
        raise ValueError("Unexpected pipeline counts or rejection reasons")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    if [row["id"] for row in rows] != ["plain", "already-thinking", "valid-tool"]:
        raise ValueError("Unexpected output records or order")
    plain, existing, tools = (row["messages"] for row in rows)
    if (
        set(rows[0]) != {"id", "messages"}
        or plain[-1]["content"] != "<think>\n\n</think>\n\n5"
        or existing[-1]["content"] != "<think>Choose a primary color.</think>\n\nBlue."
        or any("trace" in message or "score" in message for row in rows for message in row["messages"])
        or tools[1]["tool_calls"][0]["id"] != tools[2]["tool_call_id"]
    ):
        raise ValueError("Unexpected tool, thinking, or allowlist output")
    print("Verified 6 input records, 3 accepted, 3 rejected, and 0 errors.")


def verify_judge(summary_path: Path, records_path: Path, audit_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("status") != "succeeded"
            or [summary.get(key) for key in ("read", "accepted", "rejected", "errors")] != [3, 2, 1, 0]
            or summary.get("reject_reasons") != {"envloop/llm-judge:irrelevant_thinking": 1}):
        raise ValueError("Unexpected Judge summary")
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    if [record["id"] for record in records] != ["relevant", "no-thinking"]:
        raise ValueError("Unexpected Judge output records")
    audit = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    expected_offset = len((ENV_DIR / "judge-records.jsonl").read_bytes().splitlines(keepends=True)[0])
    if ([(row["offset"], row["turn"], row["relevant"], row["score"]) for row in audit]
            != [(0, 1, True, 1), (0, 2, True, 1), (expected_offset, 1, False, 0)]
            or any(row["plugin"] != "envloop/llm-judge" or not row["reason"].strip() for row in audit)):
        raise ValueError("Unexpected per-turn judgments")
    print("Verified 3 input records, 2 accepted, 1 rejected, 0 errors, and 3 per-turn judgments.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print offline pipeline summary without calling APIs")
    commands = parser.add_subparsers(dest="command", required=False)
    request = commands.add_parser("prepare")
    request.add_argument("--output", type=Path, required=True)
    request.add_argument("--namespace", required=True)
    request.add_argument("--version", required=True)
    request.add_argument("--runner", required=True)
    request.add_argument("--recipe", required=True)
    request.add_argument("--recipe-commit", required=True)
    check = commands.add_parser("verify")
    check.add_argument("--summary", type=Path, required=True)
    check.add_argument("--records", type=Path, required=True)
    check.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    if args.plan:
        raw = (ENV_DIR / "records.jsonl").read_bytes()
        pipeline = json.loads((ENV_DIR / "pipeline.json").read_text(encoding="utf-8"))
        print(json.dumps({
            "task": "envloop/sandbox-sft-data-process",
            "records": len(raw.splitlines()),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "filters": pipeline["filters"],
            "processors": pipeline["processors"],
        }, indent=2))
        return
    if args.command is None:
        parser.error("Specify --plan, prepare, or verify")
    if args.command == "prepare":
        prepare(args.output, args.namespace, args.version, args.runner, args.recipe, args.recipe_commit)
    elif args.judgments:
        verify_judge(args.summary, args.records, args.judgments)
    else:
        verify(args.summary, args.records)


if __name__ == "__main__":
    main()
