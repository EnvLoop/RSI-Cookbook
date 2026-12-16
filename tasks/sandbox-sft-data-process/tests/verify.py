"""Verifier for envloop/sandbox-sft-data-process deliverables in /output."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _verify_executed_pipeline(summary_path: Path, records_path: Path) -> list[str]:
    errors: list[str] = []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_reasons = {
        "envloop/validate-format:invalid_role": 1,
        "envloop/validate-tool-calls:invalid_tool_call": 1,
        "envloop/validate-completeness:missing_final_answer": 1,
    }
    if (
        summary.get("status") != "succeeded"
        or [summary.get(k) for k in ("read", "accepted", "rejected", "errors")] != [6, 3, 3, 0]
        or summary.get("reject_reasons") != expected_reasons
    ):
        errors.append("Executed summary.json counts or rejection reasons do not match expected fixture contract")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row.get("id") for row in rows] != ["plain", "already-thinking", "valid-tool"]:
        errors.append("Executed records.jsonl IDs or order do not match expected accepted records")
    return errors


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    dataset_path = output_dir / "dataset.json"
    request_path = output_dir / "request.json"
    report_path = output_dir / "report.json"
    raw_input_path = output_dir / "input/train/records.jsonl"

    for required in (dataset_path, request_path, report_path, raw_input_path):
        if not required.is_file():
            errors.append(f"Missing required deliverable: {required.relative_to(output_dir).as_posix()}")
    if errors:
        return 0, errors

    try:
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        request = json.loads(request_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        raw_bytes = raw_input_path.read_bytes()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to read deliverables: {exc}"]

    files = dataset.get("files") if isinstance(dataset, dict) else None
    if not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict):
        errors.append("dataset.json must record the single input split file")
    else:
        entry = files[0]
        if entry.get("size") != len(raw_bytes) or entry.get("sha256") != hashlib.sha256(raw_bytes).hexdigest():
            errors.append("dataset.json size or sha256 does not match input/train/records.jsonl")

    spec = request.get("spec") if isinstance(request, dict) else None
    if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != "sandbox":
        errors.append("request.json spec must declare schema='envloop.job/v2' and type='sandbox'")
    else:
        params = spec.get("params")
        pipeline = params.get("pipeline") if isinstance(params, dict) else None
        if not isinstance(pipeline, dict) or not isinstance(pipeline.get("filters"), list):
            errors.append("request.json spec.params.pipeline must define filters")
        budget = spec.get("budget")
        max_cost = budget.get("max_cost_usd") if isinstance(budget, dict) else None
        if isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or not math.isfinite(max_cost) or max_cost <= 0:
            errors.append("request.json spec.budget.max_cost_usd must be finite and positive")

    summary_path = output_dir / "summary.json"
    records_path = output_dir / "records.jsonl"
    if summary_path.is_file() and records_path.is_file():
        errors.extend(_verify_executed_pipeline(summary_path, records_path))

    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": "envloop/sandbox-sft-data-process",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
