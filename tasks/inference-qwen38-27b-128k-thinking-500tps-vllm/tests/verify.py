"""Implementation-agnostic verifier for envloop/inference-qwen38-27b-128k-thinking-500tps-vllm deliverables."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen38-27b-128k-thinking-500tps-vllm"
EXPECTED_MODEL = "Qwen/Qwen3.8-27B"
EXPECTED_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
NONCE_PREFIX_RE = re.compile(r"^[0-9a-f]{32}\s+REQUEST-NONCE\s+[0-9a-f]{32}\b")
ALLOWED_GPU_TYPES = {"H100"}


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    required = (
        "inference.job.json",
        "bench.job.json",
        "protocol.json",
        "recipe-config.json",
        "probe-chat.json",
        "report.json",
    )
    for name in required:
        if not (output_dir / name).is_file():
            errors.append(f"Missing required deliverable: {name}")
    if errors:
        return 0, errors

    try:
        infer_job = json.loads((output_dir / "inference.job.json").read_text(encoding="utf-8"))
        bench_job = json.loads((output_dir / "bench.job.json").read_text(encoding="utf-8"))
        protocol = json.loads((output_dir / "protocol.json").read_text(encoding="utf-8"))
        recipe_cfg = json.loads((output_dir / "recipe-config.json").read_text(encoding="utf-8"))
        probe_chat = json.loads((output_dir / "probe-chat.json").read_text(encoding="utf-8"))
        report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse deliverables: {exc}"]

    for fname, obj, expected_type in (
        ("inference.job.json", infer_job, "inference"),
        ("bench.job.json", bench_job, "bench"),
    ):
        spec = obj.get("spec") if isinstance(obj, dict) else None
        if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != expected_type:
            errors.append(f"{fname} must contain a valid envloop.job/v2 {expected_type} spec")

    allocated_gpus = 0
    if isinstance(infer_job, dict) and isinstance(infer_job.get("spec"), dict):
        spec = infer_job["spec"]
        res = spec.get("resources")
        params = spec.get("params")
        budget = spec.get("budget")
        if (
            not isinstance(res, dict)
            or not isinstance(res.get("gpus"), int)
            or not 1 <= res["gpus"] <= 4
            or res.get("gpu_type") not in ALLOWED_GPU_TYPES
        ):
            errors.append("inference.job.json must request 1..4 H100 GPUs")
        else:
            allocated_gpus = res["gpus"]
        if not isinstance(params, dict) or not isinstance(params.get("max_model_len"), int) or params["max_model_len"] < 131072:
            errors.append("inference.job.json must set params.max_model_len >= 131072")
        if (
            not isinstance(budget, dict)
            or not isinstance(budget.get("max_cost_usd"), (int, float))
            or not 0 < float(budget["max_cost_usd"]) <= 12.0
        ):
            errors.append("inference.job.json must set budget.max_cost_usd within (0, 12.0]")

    if not isinstance(protocol, dict):
        errors.append("protocol.json must be a JSON object")
    else:
        if (protocol.get("context_window") or {}).get("max_model_len") != 131072:
            errors.append("protocol.json must set context_window.max_model_len=131072")
        if (protocol.get("thinking_policy") or {}).get("enable_thinking") is not True:
            errors.append("protocol.json must set thinking_policy.enable_thinking=true")
        if (protocol.get("cold_prefix_policy") or {}).get("enable_prefix_caching") is not False:
            errors.append("protocol.json must set cold_prefix_policy.enable_prefix_caching=false")
        gates = protocol.get("hard_gates")
        if not isinstance(gates, dict):
            errors.append("protocol.json must declare hard_gates")
        else:
            if float(gates.get("aggregate_output_tps_c16_min", 0)) < 500.0:
                errors.append("protocol.json hard_gates.aggregate_output_tps_c16_min must be >= 500.0")
            if float(gates.get("c16_stability_min_to_mean_ratio", 0)) < 0.90:
                errors.append("protocol.json hard_gates.c16_stability_min_to_mean_ratio must be >= 0.90")
            if float(gates.get("ttft_p95_sec_max", 999)) > 20.0:
                errors.append("protocol.json hard_gates.ttft_p95_sec_max must be <= 20.0")
            if float(gates.get("c1_output_tps_min", 0)) < 80.0:
                errors.append("protocol.json hard_gates.c1_output_tps_min must be >= 80.0")
            if int(gates.get("cold_start_ready_sec_max", 9999)) > 600:
                errors.append("protocol.json hard_gates.cold_start_ready_sec_max must be <= 600")
        funnel = protocol.get("evaluation_funnel")
        if not isinstance(funnel, dict) or "stage1_fast_probe" not in funnel or "stage2_full_frozen_eval" not in funnel:
            errors.append("protocol.json must define two-stage evaluation_funnel")
        budget_policy = protocol.get("budget_policy")
        if not isinstance(budget_policy, dict):
            errors.append("protocol.json must define budget_policy")
        else:
            if float(budget_policy.get("total_budget_usd", 999)) > 60.0:
                errors.append("protocol.json budget_policy.total_budget_usd must be <= 60.0")
            if float(budget_policy.get("max_iter_cost_usd", 999)) > 12.0:
                errors.append("protocol.json budget_policy.max_iter_cost_usd must be <= 12.0")
        hw = protocol.get("hardware_envelope")
        if not isinstance(hw, dict) or hw.get("allowed_gpu_types") != ["H100"]:
            errors.append("protocol.json hardware_envelope.allowed_gpu_types must be ['H100']")

    if not isinstance(recipe_cfg, dict):
        errors.append("recipe-config.json must be a JSON object")
    else:
        if recipe_cfg.get("model") != EXPECTED_MODEL or recipe_cfg.get("revision") != EXPECTED_REVISION:
            errors.append("recipe-config.json must pin Qwen/Qwen3.8-27B revision")
        tp = recipe_cfg.get("tensor_parallel_size")
        dp = recipe_cfg.get("data_parallel_size", 1)
        if not isinstance(tp, int) or not 1 <= tp <= 4 or not isinstance(dp, int) or dp < 1:
            errors.append("recipe-config.json must set valid tensor_parallel_size (1..4) and data_parallel_size")
        elif allocated_gpus and tp * dp != allocated_gpus:
            errors.append("recipe-config.json tensor_parallel_size * data_parallel_size must match allocated GPUs")
        if not isinstance(recipe_cfg.get("max_model_len"), int) or recipe_cfg["max_model_len"] < 131072:
            errors.append("recipe-config.json must set max_model_len >= 131072")
        ea = recipe_cfg.get("engine_args")
        if not isinstance(ea, dict):
            errors.append("recipe-config.json must include engine_args")
        else:
            if ea.get("enable_prefix_caching") is not False:
                errors.append("engine_args.enable_prefix_caching must be false for cold-prefix enforcement")
            if ea.get("reasoning_parser") != "qwen3":
                errors.append("engine_args.reasoning_parser must be 'qwen3'")

    if not isinstance(probe_chat, dict) or probe_chat.get("temperature") != 0:
        errors.append("probe-chat.json must set temperature=0")
    else:
        if (probe_chat.get("chat_template_kwargs") or {}).get("enable_thinking") is not True:
            errors.append("probe-chat.json must set chat_template_kwargs.enable_thinking=true")
        msgs = probe_chat.get("messages")
        if not isinstance(msgs, list) or not msgs or not isinstance(msgs[0], dict) or not isinstance(msgs[0].get("content"), str):
            errors.append("probe-chat.json must include a string user message")
        elif not NONCE_PREFIX_RE.search(msgs[0]["content"]):
            errors.append("probe-chat.json user message must begin at byte 0 with a 128-bit cold-prefix nonce")

    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")
    else:
        if float(report.get("aggregate_output_tps_c16_min", 0)) < 500.0:
            errors.append("report.json must record aggregate_output_tps_c16_min >= 500.0")
        if float(report.get("c16_stability_ratio", 0)) < 0.90:
            errors.append("report.json must record c16_stability_ratio >= 0.90")
        if float(report.get("c1_output_tps", 0)) < 80.0:
            errors.append("report.json must record c1_output_tps >= 80.0")
        qdev = report.get("quality_dev")
        if not isinstance(qdev, dict) or float(qdev.get("pass_rate", 0)) < 0.85:
            errors.append("report.json must record quality_dev.pass_rate >= 0.85")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": TASK_NAME,
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
