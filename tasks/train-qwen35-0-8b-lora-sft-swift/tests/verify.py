"""Verifier for envloop/train-qwen35-0-8b-lora-sft-swift deliverables in /output."""

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    plan_path = output_dir / "plan.json"
    report_path = output_dir / "report.json"

    for required in (plan_path, report_path):
        if not required.is_file():
            errors.append(f"Missing required deliverable: {required.name}")
    if errors:
        return 0, errors

    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse JSON deliverables: {exc}"]

    if not isinstance(plan, dict):
        errors.append("plan.json must be a JSON object")
    else:
        if plan.get("recipe") != "envloop/train-sft" or plan.get("trainer") != "swift":
            errors.append("plan.json must target recipe='envloop/train-sft' with trainer='swift'")
        if plan.get("model") != "Qwen/Qwen3.5-0.8B" or plan.get("steps") != 4 or plan.get("records") != 4:
            errors.append("plan.json must configure Qwen/Qwen3.5-0.8B with 4 steps over 4 records")
        digest = plan.get("sha256")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            errors.append("plan.json must record a valid 64-hex fixture sha256")

    if not isinstance(report, dict):
        errors.append("report.json must be a JSON object")
    else:
        status = report.get("status")
        if status == "passed":
            observations = report.get("observations")
            if not isinstance(observations, list) or [row.get("step") for row in observations if isinstance(row, dict)] != [1, 2, 3, 4]:
                errors.append("Live training report.json must contain optimizer observations for steps 1..4")
            elif not all(
                isinstance(row.get("data"), dict) and isinstance(row["data"].get("loss"), (int, float))
                and not isinstance(row["data"].get("loss"), bool) and math.isfinite(row["data"]["loss"])
                for row in observations if isinstance(row, dict)
            ):
                errors.append("Live training observations must record finite numeric loss per step")
            if report.get("cleanup_confirmed") is not True:
                errors.append("Live training report.json must confirm GPU release (cleanup_confirmed=true)")
            if not isinstance(report.get("checkpoint"), str) or not report["checkpoint"].startswith("envloop://checkpoints/"):
                errors.append("Live training report.json must record a verified envloop://checkpoints/... URI")
        elif status != "prepared":
            errors.append(f"Unexpected report.json status: {status!r}")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": "envloop/train-qwen35-0-8b-lora-sft-swift",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
