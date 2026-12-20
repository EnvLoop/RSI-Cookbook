"""Verifier for envloop/train-qwen38-27b-tb21-full-sft-swift-vllm deliverables in /output."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

BLACKLISTED_TOKENS = ("terminal-bench", "terminalbench", "tbench")


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    plan_path = output_dir / "plan.json"
    data_recipe_path = output_dir / "data-recipe.json"
    profile_path = output_dir / "train-profile.json"
    report_path = output_dir / "report.json"

    for required in (plan_path, data_recipe_path, profile_path, report_path):
        if not required.is_file():
            errors.append(f"Missing required deliverable: {required.name}")
    if errors:
        return 0, errors

    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        data_recipe = json.loads(data_recipe_path.read_text(encoding="utf-8"))
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse JSON deliverables: {exc}"]

    if not isinstance(plan, dict) or plan.get("model") != "Qwen/Qwen3.8-27B":
        errors.append("plan.json must target model='Qwen/Qwen3.8-27B'")
    else:
        assets = plan.get("assets")
        required_assets = ("bash_runner", "harbor_runner", "data_prepare_recipe", "train_recipe", "inference_recipe", "benchmark_dataset")
        if not isinstance(assets, dict) or not all(k in assets for k in required_assets):
            errors.append("plan.json must record pinned runner, recipe, and benchmark asset references")
        if plan.get("sequential_gpu_release") is not True:
            errors.append("plan.json must enforce sequential_gpu_release=true under 8-GPU project cap")
        milestones = plan.get("milestones")
        if not isinstance(milestones, dict) or not all(m in milestones for m in ("M0", "M1", "M2", "M3")):
            errors.append("plan.json must define M0-M3 RSI milestones")

    if not isinstance(data_recipe, dict):
        errors.append("data-recipe.json must be a JSON object")
    else:
        sources = data_recipe.get("sources")
        if not isinstance(sources, list) or not sources:
            errors.append("data-recipe.json must declare at least one source")
        else:
            for item in sources:
                repo = str(item.get("hf_dataset") or item.get("local_path") or "").lower() if isinstance(item, dict) else ""
                if any(token in repo for token in BLACKLISTED_TOKENS):
                    errors.append(f"data-recipe.json includes blacklisted Terminal-Bench source: {repo}")
        dedup_ngram = data_recipe.get("dedup_ngram")
        if not isinstance(dedup_ngram, int) or isinstance(dedup_ngram, bool) or dedup_ngram < 13:
            errors.append("data-recipe.json must set dedup_ngram >= 13")
        if data_recipe.get("require_verified_pass") is not True:
            errors.append("data-recipe.json must keep require_verified_pass=true")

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
            not isinstance(gpus, int)
            or isinstance(gpus, bool)
            or not isinstance(micro, int)
            or isinstance(micro, bool)
            or not isinstance(accum, int)
            or isinstance(accum, bool)
            or gpus != 8
            or micro < 1
            or accum < 1
            or gpus * micro * accum != 32
        ):
            errors.append("train-profile.json must use 8 GPUs with effective global batch size 32")
        if params.get("lora_rank") != 0 or params.get("loss_scope") != "all_assistant":
            errors.append("train-profile.json must configure full-parameter SFT (lora_rank=0, loss_scope='all_assistant')")
        if not (params.get("packing") is True and params.get("use_liger_kernel") is True and params.get("freeze_vit") is True):
            errors.append("train-profile.json must enable packing, use_liger_kernel, and freeze_vit")
        mem_mb = resources.get("memory_mb")
        storage_mb = resources.get("storage_mb")
        if not isinstance(mem_mb, int) or mem_mb < 524288 or not isinstance(storage_mb, int) or storage_mb < 524288:
            errors.append("train-profile.json must allocate at least 524288 MiB host RAM and disk for 55 GB checkpoints")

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
        "task": "envloop/train-qwen38-27b-tb21-full-sft-swift-vllm",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
