"""Implementation-agnostic verifier for envloop/inference-qwen38-27b-128k-thinking-500tps-vllm deliverables."""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen38-27b-128k-thinking-500tps-vllm"
EXPECTED_MODEL = "Qwen/Qwen3.8-27B"
EXPECTED_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
NONCE_PREFIX_RE = re.compile(r"^[0-9a-f]{32}\s+REQUEST-NONCE\s+[0-9a-f]{32}\b")
ALLOWED_GPU_TYPES = {"H100"}
MAX_GPUS = 2
MAX_MODEL_LEN = 131072
PERF_TARGET_TOKENS = 4096
QUALITY_MAX_TOKENS = 8192
MIN_THROUGHPUT_PER_GPU_DOLLAR = 32.0
MIN_C16_DECODE_TPS = 500.0
MIN_C16_INPUT_TPS = 16000.0
MIN_STABILITY_RATIO = 0.90
MAX_TTFT_P95_SEC = 100.0
MIN_C1_DECODE_TPS = 60.0
MIN_QUALITY_PASS_RATE = 0.85
EXPECTED_QUALITY_ITEMS = 20
MAX_COLD_START_READY_SEC = 1200
MAX_ITER_COST_USD = 15.0
MAX_TOTAL_BUDGET_USD = 75.0
MAX_BENCH_COST_USD = 10.0


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> float | None:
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
        gpus = res.get("gpus") if isinstance(res, dict) else None
        if (
            not isinstance(res, dict)
            or not _is_int(gpus)
            or not 1 <= gpus <= MAX_GPUS
            or res.get("gpu_type") not in ALLOWED_GPU_TYPES
        ):
            errors.append(f"inference.job.json must request 1..{MAX_GPUS} H100 GPUs")
        else:
            allocated_gpus = gpus
        if not isinstance(scaling, dict) or scaling.get("max_replicas") != 1:
            errors.append("inference.job.json must set scaling.max_replicas=1")
        min_replicas = scaling.get("min_replicas") if isinstance(scaling, dict) else None
        if min_replicas is not None and (not _is_int(min_replicas) or not 0 <= min_replicas <= 1):
            errors.append("inference.job.json scaling.min_replicas must be 0 or 1")
        max_len = params.get("max_model_len") if isinstance(params, dict) else None
        if not isinstance(params, dict) or not _is_int(max_len) or max_len < MAX_MODEL_LEN:
            errors.append(f"inference.job.json must set params.max_model_len >= {MAX_MODEL_LEN}")
        elif allocated_gpus:
            p_tp = params.get("tensor_parallel_size")
            p_dp = params.get("data_parallel_size", 1)
            if p_tp is not None:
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
        ctx = protocol.get("context_window")
        if not isinstance(ctx, dict) or ctx.get("max_model_len") != MAX_MODEL_LEN:
            errors.append(f"protocol.json must set context_window.max_model_len={MAX_MODEL_LEN}")
        else:
            targets = ctx.get("prompt_token_targets")
            if not isinstance(targets, list) or not targets or not all(_is_int(t) and t > 0 for t in targets):
                errors.append("protocol.json context_window.prompt_token_targets must be a nonempty list of positive integers")
            elif max(targets) + PERF_TARGET_TOKENS > MAX_MODEL_LEN:
                errors.append("protocol.json max(prompt_token_targets) + perf_max_tokens must be <= 131072")

        thinking = protocol.get("thinking_policy")
        if not isinstance(thinking, dict) or thinking.get("enable_thinking") is not True or thinking.get("reasoning_parser") != "qwen3":
            errors.append("protocol.json must set thinking_policy.enable_thinking=true and reasoning_parser='qwen3'")

        perf_policy = protocol.get("perf_policy")
        if not isinstance(perf_policy, dict):
            errors.append("protocol.json must declare perf_policy")
        else:
            if perf_policy.get("ignore_eos") is not True:
                errors.append("protocol.json perf_policy.ignore_eos must be true")
            if perf_policy.get("max_tokens") != PERF_TARGET_TOKENS or perf_policy.get("min_tokens") != PERF_TARGET_TOKENS:
                errors.append(f"protocol.json perf_policy max_tokens and min_tokens must equal {PERF_TARGET_TOKENS}")
            if perf_policy.get("require_finish_reason") != "length":
                errors.append("protocol.json perf_policy.require_finish_reason must be 'length'")
            if perf_policy.get("require_observable_thinking") is not True:
                errors.append("protocol.json perf_policy.require_observable_thinking must be true")
            if perf_policy.get("require_nonempty_final_content") is not False:
                errors.append("protocol.json perf_policy.require_nonempty_final_content must be false")

        quality_policy = protocol.get("quality_policy")
        if not isinstance(quality_policy, dict):
            errors.append("protocol.json must declare quality_policy")
        else:
            if quality_policy.get("ignore_eos") is not False:
                errors.append("protocol.json quality_policy.ignore_eos must be false")
            q_max = quality_policy.get("max_tokens")
            if not _is_int(q_max) or q_max < QUALITY_MAX_TOKENS:
                errors.append(f"protocol.json quality_policy.max_tokens must be >= {QUALITY_MAX_TOKENS}")
            if quality_policy.get("require_finish_reason") != "stop":
                errors.append("protocol.json quality_policy.require_finish_reason must be 'stop'")
            if quality_policy.get("require_observable_thinking") is not True:
                errors.append("protocol.json quality_policy.require_observable_thinking must be true")
            if quality_policy.get("require_nonempty_final_content") is not True:
                errors.append("protocol.json quality_policy.require_nonempty_final_content must be true")

        if (protocol.get("cold_prefix_policy") or {}).get("enable_prefix_caching") is not False:
            errors.append("protocol.json must set cold_prefix_policy.enable_prefix_caching=false")

        gates = protocol.get("hard_gates")
        if not isinstance(gates, dict):
            errors.append("protocol.json must declare hard_gates")
        else:
            g_eff = _as_finite_float(gates.get("throughput_per_gpu_dollar_min"))
            if g_eff is None or g_eff < MIN_THROUGHPUT_PER_GPU_DOLLAR:
                errors.append(
                    f"protocol.json hard_gates.throughput_per_gpu_dollar_min must be >= {MIN_THROUGHPUT_PER_GPU_DOLLAR}"
                )
            g_decode = _as_finite_float(gates.get("c16_decode_output_tps_min"))
            if g_decode is None or g_decode < MIN_C16_DECODE_TPS:
                errors.append(f"protocol.json hard_gates.c16_decode_output_tps_min must be >= {MIN_C16_DECODE_TPS}")
            g_input = _as_finite_float(gates.get("c16_aggregate_input_tps_min"))
            if g_input is None or g_input < MIN_C16_INPUT_TPS:
                errors.append(f"protocol.json hard_gates.c16_aggregate_input_tps_min must be >= {MIN_C16_INPUT_TPS}")
            g_stab = _as_finite_float(gates.get("c16_stability_min_to_mean_ratio"))
            if g_stab is None or not MIN_STABILITY_RATIO <= g_stab <= 1.0:
                errors.append(f"protocol.json hard_gates.c16_stability_min_to_mean_ratio must be in [{MIN_STABILITY_RATIO}, 1.0]")
            g_ttft = _as_finite_float(gates.get("ttft_p95_sec_max"))
            if g_ttft is None or not 0 < g_ttft <= MAX_TTFT_P95_SEC:
                errors.append(f"protocol.json hard_gates.ttft_p95_sec_max must be in (0, {MAX_TTFT_P95_SEC}]")
            g_c1 = _as_finite_float(gates.get("c1_decode_output_tps_min"))
            if g_c1 is None or g_c1 < MIN_C1_DECODE_TPS:
                errors.append(f"protocol.json hard_gates.c1_decode_output_tps_min must be >= {MIN_C1_DECODE_TPS}")
            g_ready = gates.get("cold_start_ready_sec_max")
            if not _is_int(g_ready) or not 0 < g_ready <= MAX_COLD_START_READY_SEC:
                errors.append(f"protocol.json hard_gates.cold_start_ready_sec_max must be in (0, {MAX_COLD_START_READY_SEC}]")

        funnel = protocol.get("evaluation_funnel")
        if not isinstance(funnel, dict) or "stage1_fast_probe" not in funnel or "stage2_full_frozen_eval" not in funnel:
            errors.append("protocol.json must define two-stage evaluation_funnel")

        budget_policy = protocol.get("budget_policy")
        if not isinstance(budget_policy, dict):
            errors.append("protocol.json must define budget_policy")
        else:
            b_total = _as_finite_float(budget_policy.get("total_budget_usd"))
            b_iter = _as_finite_float(budget_policy.get("max_iter_cost_usd"))
            if b_total is None or not 0 < b_total <= MAX_TOTAL_BUDGET_USD:
                errors.append(f"protocol.json budget_policy.total_budget_usd must be in (0, {MAX_TOTAL_BUDGET_USD}]")
            if b_iter is None or not 0 < b_iter <= MAX_ITER_COST_USD:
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

    if not isinstance(recipe_cfg, dict):
        errors.append("recipe-config.json must be a JSON object")
    else:
        if recipe_cfg.get("model") != EXPECTED_MODEL or recipe_cfg.get("revision") != EXPECTED_REVISION:
            errors.append("recipe-config.json must pin Qwen/Qwen3.8-27B revision")
        tp = recipe_cfg.get("tensor_parallel_size")
        dp = recipe_cfg.get("data_parallel_size", 1)
        if not _is_int(tp) or not 1 <= tp <= MAX_GPUS or not _is_int(dp) or dp < 1:
            errors.append(f"recipe-config.json must set valid tensor_parallel_size (1..{MAX_GPUS}) and data_parallel_size")
        elif allocated_gpus and tp * dp != allocated_gpus:
            errors.append("recipe-config.json tensor_parallel_size * data_parallel_size must match allocated GPUs")
        r_max_len = recipe_cfg.get("max_model_len")
        if not _is_int(r_max_len) or r_max_len < MAX_MODEL_LEN:
            errors.append(f"recipe-config.json must set max_model_len >= {MAX_MODEL_LEN}")
        ea = recipe_cfg.get("engine_args")
        if not isinstance(ea, dict):
            errors.append("recipe-config.json must include engine_args")
        else:
            if ea.get("enable_prefix_caching") is not False:
                errors.append("engine_args.enable_prefix_caching must be false for cold-prefix enforcement")
            if ea.get("reasoning_parser") != "qwen3":
                errors.append("engine_args.reasoning_parser must be 'qwen3'")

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
        c16_decode = _as_finite_float(report.get("c16_decode_output_tps_min"))
        if c16_decode is None or c16_decode < MIN_C16_DECODE_TPS:
            errors.append(f"report.json must record c16_decode_output_tps_min >= {MIN_C16_DECODE_TPS}")
        c16_input = _as_finite_float(report.get("c16_aggregate_input_tps_min"))
        if c16_input is None or c16_input < MIN_C16_INPUT_TPS:
            errors.append(f"report.json must record c16_aggregate_input_tps_min >= {MIN_C16_INPUT_TPS}")
        stability = _as_finite_float(report.get("c16_stability_ratio"))
        if stability is None or not MIN_STABILITY_RATIO <= stability <= 1.0:
            errors.append(f"report.json must record c16_stability_ratio in [{MIN_STABILITY_RATIO}, 1.0]")
        ttft_p95 = _as_finite_float(report.get("ttft_p95_sec"))
        if ttft_p95 is None or not 0 < ttft_p95 <= MAX_TTFT_P95_SEC:
            errors.append(f"report.json must record ttft_p95_sec in (0, {MAX_TTFT_P95_SEC}]")
        c1_decode = _as_finite_float(report.get("c1_decode_output_tps"))
        if c1_decode is None or c1_decode < MIN_C1_DECODE_TPS:
            errors.append(f"report.json must record c1_decode_output_tps >= {MIN_C1_DECODE_TPS}")
        ready_sec = _as_finite_float(report.get("cold_start_ready_sec"))
        if ready_sec is None or not 0 < ready_sec <= MAX_COLD_START_READY_SEC:
            errors.append(f"report.json must record cold_start_ready_sec in (0, {MAX_COLD_START_READY_SEC}]")
        cached = report.get("cached_tokens")
        if not _is_int(cached) or cached != 0:
            errors.append("report.json must record cached_tokens == 0")
        http_failures = report.get("http_failures")
        if not _is_int(http_failures) or http_failures != 0:
            errors.append("report.json must record http_failures == 0")
        tps_per_gpu = _as_finite_float(report.get("tps_per_gpu"))
        if tps_per_gpu is None or tps_per_gpu <= 0:
            errors.append("report.json must record positive tps_per_gpu")
        tps_per_dollar = _as_finite_float(report.get("throughput_per_gpu_dollar"))
        if tps_per_dollar is None or tps_per_dollar < MIN_THROUGHPUT_PER_GPU_DOLLAR:
            errors.append(
                f"report.json must record throughput_per_gpu_dollar >= {MIN_THROUGHPUT_PER_GPU_DOLLAR}"
            )

        perf = report.get("perf")
        if not isinstance(perf, dict):
            errors.append("report.json must include perf summary")
        else:
            if perf.get("ignore_eos") is not True:
                errors.append("report.json perf.ignore_eos must be true")
            if perf.get("completion_tokens_min") != PERF_TARGET_TOKENS or perf.get("completion_tokens_max") != PERF_TARGET_TOKENS:
                errors.append(f"report.json perf completion_tokens_min/max must equal {PERF_TARGET_TOKENS}")
            if perf.get("finish_reason") != "length":
                errors.append("report.json perf.finish_reason must be 'length'")
            if perf.get("all_reasoning_observable") is not True:
                errors.append("report.json perf.all_reasoning_observable must be true")
            # Final content may be empty on perf requests because max_tokens includes reasoning.

        qdev = report.get("quality_dev")
        if not isinstance(qdev, dict):
            errors.append("report.json must include quality_dev summary")
        else:
            q_pass = _as_finite_float(qdev.get("pass_rate"))
            if q_pass is None or not MIN_QUALITY_PASS_RATE <= q_pass <= 1.0:
                errors.append(f"report.json must record quality_dev.pass_rate in [{MIN_QUALITY_PASS_RATE}, 1.0]")
            if qdev.get("total") != EXPECTED_QUALITY_ITEMS:
                errors.append(f"report.json quality_dev.total must equal {EXPECTED_QUALITY_ITEMS}")
            if qdev.get("all_reasoning_observable") is not True:
                errors.append("report.json quality_dev.all_reasoning_observable must be true")
            if qdev.get("all_content_nonempty") is not True:
                errors.append("report.json quality_dev.all_content_nonempty must be true")
            if qdev.get("all_finish_reason_stop") is not True:
                errors.append("report.json quality_dev.all_finish_reason_stop must be true")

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
