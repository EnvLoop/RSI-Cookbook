"""Verifier for envloop/train-qwen38-27b-caxworld-lora-sft-swift-vllm deliverables in /output."""

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    plan_path = output_dir / "plan.json"
    profile_path = output_dir / "train-profile.json"
    report_path = output_dir / "report.json"

    for required in (plan_path, profile_path, report_path):
        if not required.is_file():
            errors.append(f"Missing required deliverable: {required.name}")
    if errors:
        return 0, errors

    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse JSON deliverables: {exc}"]

    if not isinstance(plan, dict) or plan.get("model") != "Qwen/Qwen3.8-27B":
        errors.append("plan.json must target model='Qwen/Qwen3.8-27B'")
    else:
        assets = plan.get("assets")
        if not isinstance(assets, dict) or not all(k in assets for k in ("runner", "train", "inference")):
            errors.append("plan.json must record pinned runner, train, and inference asset digests")

    train_cfg = profile.get("train") if isinstance(profile, dict) else None
    resources = train_cfg.get("resources") if isinstance(train_cfg, dict) else None
    params = train_cfg.get("params") if isinstance(train_cfg, dict) else None
    if not isinstance(resources, dict) or not isinstance(params, dict):
        errors.append("train-profile.json must include train.resources and train.params")
    else:
        gpus = resources.get("gpus")
        micro = params.get("per_device_train_batch_size")
        accum = params.get("gradient_accumulation_steps")
        if (
            not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (gpus, micro, accum))
            or int(gpus) * int(micro) * int(accum) != 32
        ):
            errors.append("train-profile.json must preserve effective global batch size 32 (gpus * microbatch * accumulation)")

    if not isinstance(report, dict):
        errors.append("report.json must be a JSON object")
    else:
        status = report.get("status")
        if status in {"passed", "trained"}:
            if report.get("cleanup_errors"):
                errors.append("Live report.json recorded non-empty cleanup_errors")
            if status == "passed":
                scores = report.get("scores")
                delta = scores.get("delta") if isinstance(scores, dict) else None
                if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
                    errors.append("Passed evaluation report.json must record a finite scores.delta")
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
        "task": "envloop/train-qwen38-27b-caxworld-lora-sft-swift-vllm",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
