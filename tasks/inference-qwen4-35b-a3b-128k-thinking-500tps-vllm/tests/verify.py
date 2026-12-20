"""Implementation-agnostic verifier for envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm deliverables."""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, TypeGuard

TASK_NAME = "envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm"
EXPECTED_MODEL = "Qwen/Qwen4-35B-A3B"
EXPECTED_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
NONCE_PREFIX_RE = re.compile(r"^[0-9a-f]{32}\s+REQUEST-NONCE\s+[0-9a-f]{32}\b")
ALLOWED_GPU_TYPES = {"H100"}
MAX_GPUS = 2
MIN_MEMORY_MB = 131072
MIN_THROUGHPUT_PER_GPU_DOLLAR = 64.0
MIN_C16_TPS = 500.0
MIN_STABILITY_RATIO = 0.90
MAX_TTFT_P95_SEC = 40.0
MIN_C1_TPS = 80.0
MIN_QUALITY_PASS_RATE = 0.85
MAX_COLD_START_READY_SEC = 1200
MAX_TOTAL_BUDGET_USD = 40.0
MAX_ITER_COST_USD = 10.0
MAX_BENCH_COST_USD = 5.0


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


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
        scaling = spec.get("scaling")
        params = spec.get("params")
        budget = spec.get("budget")
        if (
            not isinstance(res, dict)
            or not _is_int(res.get("gpus"))
            or not 1 <= res["gpus"] <= MAX_GPUS
            or res.get("gpu_type") not in ALLOWED_GPU_TYPES
        ):
            errors.append(f"inference.job.json must request 1..{MAX_GPUS} H100 GPUs")
        else:
            allocated_gpus = res["gpus"]
        if not isinstance(res, dict) or not _is_int(res.get("memory_mb")) or res["memory_mb"] < MIN_MEMORY_MB:
            errors.append(f"inference.job.json must request resources.memory_mb >= {MIN_MEMORY_MB}")
        if not isinstance(scaling, dict) or not _is_int(scaling.get("max_replicas")) or scaling["max_replicas"] != 1:
            errors.append("inference.job.json scaling.max_replicas must be 1")
        if not isinstance(params, dict) or not _is_int(params.get("max_model_len")) or params["max_model_len"] < 131072:
            errors.append("inference.job.json must set params.max_model_len >= 131072")
        elif allocated_gpus and params.get("tensor_parallel_size") is not None:
            p_tp = params.get("tensor_parallel_size")
            p_dp = params.get("data_parallel_size", 1)
            if not _is_int(p_tp) or not _is_int(p_dp) or p_tp < 1 or p_dp < 1 or p_tp * p_dp != allocated_gpus:
                errors.append("inference.job.json params tensor_parallel_size * data_parallel_size must match allocated GPUs")
        max_cost = _as_finite_float(budget.get("max_cost_usd")) if isinstance(budget, dict) else None
        if max_cost is None or not 0 < max_cost <= MAX_ITER_COST_USD:
            errors.append(f"inference.job.json must set budget.max_cost_usd within (0, {MAX_ITER_COST_USD}]")

    if isinstance(bench_job, dict) and isinstance(bench_job.get("spec"), dict):
        b_budget = bench_job["spec"].get("budget")
        b_cost = _as_finite_float(b_budget.get("max_cost_usd")) if isinstance(b_budget, dict) else None
        if b_cost is None or not 0 < b_cost <= MAX_BENCH_COST_USD:
            errors.append(f"bench.job.json must set budget.max_cost_usd within (0, {MAX_BENCH_COST_USD}]")

    if not isinstance(protocol, dict):
        errors.append("protocol.json must be a JSON object")
    else:
        model_info = protocol.get("model")
        if (
            not isinstance(model_info, dict)
            or model_info.get("id") != EXPECTED_MODEL
            or model_info.get("revision") != EXPECTED_REVISION
        ):
            errors.append("protocol.json must pin Qwen/Qwen4-35B-A3B revision")
        if (protocol.get("context_window") or {}).get("max_model_len") != 131072:
            errors.append("protocol.json must set context_window.max_model_len=131072")
        thinking = protocol.get("thinking_policy")
        if not isinstance(thinking, dict) or thinking.get("enable_thinking") is not True:
            errors.append("protocol.json must set thinking_policy.enable_thinking=true")
        elif thinking.get("reasoning_parser") != "qwen4" or thinking.get("tokenizer_mode") != "qwen4":
            errors.append("protocol.json must set thinking_policy reasoning_parser='qwen4' and tokenizer_mode='qwen4'")
        if (protocol.get("cold_prefix_policy") or {}).get("enable_prefix_caching") is not False:
            errors.append("protocol.json must set cold_prefix_policy.enable_prefix_caching=false")
        gates = protocol.get("hard_gates")
        if not isinstance(gates, dict):
            errors.append("protocol.json must declare hard_gates")
        else:
            eff_gate = _as_finite_float(gates.get("throughput_per_gpu_dollar_min"))
            if eff_gate is None or eff_gate < MIN_THROUGHPUT_PER_GPU_DOLLAR:
                errors.append(
                    f"protocol.json hard_gates.throughput_per_gpu_dollar_min must be >= {MIN_THROUGHPUT_PER_GPU_DOLLAR}"
                )
            c16_gate = _as_finite_float(gates.get("aggregate_output_tps_c16_min"))
            if c16_gate is None or c16_gate < MIN_C16_TPS:
                errors.append(f"protocol.json hard_gates.aggregate_output_tps_c16_min must be >= {MIN_C16_TPS}")
            stab_gate = _as_finite_float(gates.get("c16_stability_min_to_mean_ratio"))
            if stab_gate is None or not MIN_STABILITY_RATIO <= stab_gate <= 1.0:
                errors.append(f"protocol.json hard_gates.c16_stability_min_to_mean_ratio must be in [{MIN_STABILITY_RATIO}, 1.0]")
            ttft_gate = _as_finite_float(gates.get("ttft_p95_sec_max"))
            if ttft_gate is None or not 0 < ttft_gate <= MAX_TTFT_P95_SEC:
                errors.append(f"protocol.json hard_gates.ttft_p95_sec_max must be in (0, {MAX_TTFT_P95_SEC}]")
            c1_gate = _as_finite_float(gates.get("c1_output_tps_min"))
            if c1_gate is None or c1_gate < MIN_C1_TPS:
                errors.append(f"protocol.json hard_gates.c1_output_tps_min must be >= {MIN_C1_TPS}")
            q_gate = _as_finite_float(gates.get("quality_dev_min_pass_rate"))
            if q_gate is None or not MIN_QUALITY_PASS_RATE <= q_gate <= 1.0:
                errors.append(f"protocol.json hard_gates.quality_dev_min_pass_rate must be in [{MIN_QUALITY_PASS_RATE}, 1.0]")
            ready_gate = gates.get("cold_start_ready_sec_max")
            if not _is_int(ready_gate) or not 0 < ready_gate <= MAX_COLD_START_READY_SEC:
                errors.append(f"protocol.json hard_gates.cold_start_ready_sec_max must be in (0, {MAX_COLD_START_READY_SEC}]")
        funnel = protocol.get("evaluation_funnel")
        if not isinstance(funnel, dict) or "stage1_fast_probe" not in funnel or "stage2_full_frozen_eval" not in funnel:
            errors.append("protocol.json must define two-stage evaluation_funnel")
        budget_policy = protocol.get("budget_policy")
        if not isinstance(budget_policy, dict):
            errors.append("protocol.json must define budget_policy")
        else:
            total_budget = _as_finite_float(budget_policy.get("total_budget_usd"))
            iter_budget = _as_finite_float(budget_policy.get("max_iter_cost_usd"))
            if total_budget is None or not 0 < total_budget <= MAX_TOTAL_BUDGET_USD:
                errors.append(f"protocol.json budget_policy.total_budget_usd must be in (0, {MAX_TOTAL_BUDGET_USD}]")
            if iter_budget is None or not 0 < iter_budget <= MAX_ITER_COST_USD:
                errors.append(f"protocol.json budget_policy.max_iter_cost_usd must be in (0, {MAX_ITER_COST_USD}]")
        hw = protocol.get("hardware_envelope")
        if not isinstance(hw, dict):
            errors.append("protocol.json must define hardware_envelope")
        else:
            if hw.get("allowed_gpu_types") != ["H100"]:
                errors.append("protocol.json hardware_envelope.allowed_gpu_types must be ['H100']")
            if not _is_int(hw.get("max_gpus")) or not 1 <= hw["max_gpus"] <= MAX_GPUS:
                errors.append(f"protocol.json hardware_envelope.max_gpus must be within 1..{MAX_GPUS}")
            if hw.get("max_replicas") != 1:
                errors.append("protocol.json hardware_envelope.max_replicas must be 1")
            if not _is_int(hw.get("min_memory_mb")) or hw["min_memory_mb"] < MIN_MEMORY_MB:
                errors.append(f"protocol.json hardware_envelope.min_memory_mb must be >= {MIN_MEMORY_MB}")

    if not isinstance(recipe_cfg, dict):
        errors.append("recipe-config.json must be a JSON object")
    else:
        if recipe_cfg.get("model") != EXPECTED_MODEL or recipe_cfg.get("revision") != EXPECTED_REVISION:
            errors.append("recipe-config.json must pin Qwen/Qwen4-35B-A3B revision")
        tp = recipe_cfg.get("tensor_parallel_size")
        dp = recipe_cfg.get("data_parallel_size", 1)
        if not _is_int(tp) or not 1 <= tp <= MAX_GPUS or not _is_int(dp) or dp < 1:
            errors.append(f"recipe-config.json must set valid tensor_parallel_size (1..{MAX_GPUS}) and data_parallel_size")
        elif allocated_gpus and tp * dp != allocated_gpus:
            errors.append("recipe-config.json tensor_parallel_size * data_parallel_size must match allocated GPUs")
        if not _is_int(recipe_cfg.get("max_model_len")) or recipe_cfg["max_model_len"] < 131072:
            errors.append("recipe-config.json must set max_model_len >= 131072")
        ea = recipe_cfg.get("engine_args")
        if not isinstance(ea, dict):
            errors.append("recipe-config.json must include engine_args")
        else:
            if ea.get("enable_prefix_caching") is not False:
                errors.append("engine_args.enable_prefix_caching must be false for cold-prefix enforcement")
            if ea.get("reasoning_parser") != "qwen4":
                errors.append("engine_args.reasoning_parser must be 'qwen4'")
            if ea.get("tokenizer_mode") != "qwen4":
                errors.append("engine_args.tokenizer_mode must be 'qwen4'")
            if ea.get("trust_remote_code") is not True:
                errors.append("engine_args.trust_remote_code must be true")

    if not isinstance(probe_chat, dict) or _as_finite_float(probe_chat.get("temperature")) != 0.0:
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
        c16_min = _as_finite_float(report.get("aggregate_output_tps_c16_min"))
        if c16_min is None or c16_min < MIN_C16_TPS:
            errors.append(f"report.json must record aggregate_output_tps_c16_min >= {MIN_C16_TPS}")
        stability = _as_finite_float(report.get("c16_stability_ratio"))
        if stability is None or not MIN_STABILITY_RATIO <= stability <= 1.0:
            errors.append(f"report.json must record c16_stability_ratio in [{MIN_STABILITY_RATIO}, 1.0]")
        ttft_p95 = _as_finite_float(report.get("ttft_p95_sec"))
        if ttft_p95 is None or not 0 < ttft_p95 <= MAX_TTFT_P95_SEC:
            errors.append(f"report.json must record ttft_p95_sec within (0, {MAX_TTFT_P95_SEC}]")
        c1_tps = _as_finite_float(report.get("c1_output_tps"))
        if c1_tps is None or c1_tps < MIN_C1_TPS:
            errors.append(f"report.json must record c1_output_tps >= {MIN_C1_TPS}")
        qdev = report.get("quality_dev")
        q_pass = _as_finite_float(qdev.get("pass_rate")) if isinstance(qdev, dict) else None
        if q_pass is None or not MIN_QUALITY_PASS_RATE <= q_pass <= 1.0:
            errors.append(f"report.json must record quality_dev.pass_rate in [{MIN_QUALITY_PASS_RATE}, 1.0]")
        if report.get("cached_tokens") != 0 or isinstance(report.get("cached_tokens"), bool):
            errors.append("report.json must record cached_tokens == 0")
        ready_sec = _as_finite_float(report.get("cold_start_ready_sec"))
        if ready_sec is None or not 0 < ready_sec <= MAX_COLD_START_READY_SEC:
            errors.append(f"report.json must record cold_start_ready_sec within (0, {MAX_COLD_START_READY_SEC}]")
        tps_per_gpu = _as_finite_float(report.get("tps_per_gpu"))
        if tps_per_gpu is None or tps_per_gpu <= 0:
            errors.append("report.json must record positive tps_per_gpu")
        tps_per_dollar = _as_finite_float(report.get("throughput_per_gpu_dollar"))
        if tps_per_dollar is None or tps_per_dollar < MIN_THROUGHPUT_PER_GPU_DOLLAR:
            errors.append(
                f"report.json must record throughput_per_gpu_dollar >= {MIN_THROUGHPUT_PER_GPU_DOLLAR}"
            )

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
