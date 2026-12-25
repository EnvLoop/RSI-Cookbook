"""Implementation-agnostic verifier for envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm deliverables.

The frozen protocol defines Roofline-90 stretch gates derived from the offline physical
Roofline calculator (`throughput_per_gpu_dollar >= 178.3858`, `aggregate_output_tps_c16_min
>= 2779.2501`, `ttft_p95_sec <= 4.2017`, `c1_output_tps >= 1044.3241`). Those gates are far
above practical cold-prefix 128K serving wall time, so the verifier rewards a valid,
internally consistent, protocol-compliant submission with honest gate accounting rather
than requiring the stretch gates to pass. Fabricated gate passes are rejected.
"""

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
GPU_HOURLY_USD = 7.79
REPLICA_HOURLY_USD = 15.58
TARGET_RATIO = 0.90
IDEAL_TPS_PER_GPU_DOLLAR = 198.2064
IDEAL_TPS_TOTAL_B16 = 3088.0557
IDEAL_TPS_TOTAL_B1 = 1160.3601
ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR = 178.3858
ROOFLINE_TARGET_TPS_TOTAL = 2779.2501
ROOFLINE_TARGET_TPS_PER_GPU = 1389.6251
ROOFLINE_TARGET_C1_TPS = 1044.3241
ROOFLINE_PREFILL_BOUND_SEC = 3.7815407
ROOFLINE_MAX_TTFT_P95_SEC = 4.2017
ROOFLINE_DECODE_STEP_BOUND_MS = 5.181254
ROOFLINE_EVAL_WINDOW_BOUND_SEC = 10.983483
ROOFLINE_WEIGHTS_GB = 68.8495
ROOFLINE_KV_CACHE_GB = 36.9855
ROOFLINE_VRAM_GB = 160.0
MIN_THROUGHPUT_PER_GPU_DOLLAR = ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR
MIN_C16_TPS = ROOFLINE_TARGET_TPS_TOTAL
MIN_STABILITY_RATIO = 0.90
MAX_TTFT_P95_SEC = ROOFLINE_MAX_TTFT_P95_SEC
MIN_C1_TPS = ROOFLINE_TARGET_C1_TPS
MIN_QUALITY_PASS_RATE = 0.85
MAX_COLD_START_READY_SEC = 1200
MAX_TOTAL_BUDGET_USD = 35.0
MAX_GPU_BUDGET_USD = 30.0
MAX_AGENT_BUDGET_USD = 5.0
MAX_ITER_COST_USD = 10.0
MAX_BENCH_COST_USD = 5.0
TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled"}


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _close(actual: float | None, expected: float, tolerance: float = 1e-4) -> bool:
    if actual is None:
        return False
    scale = max(1.0, abs(expected))
    return abs(actual - expected) <= tolerance * scale


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _check_protocol(protocol: object, errors: list[str]) -> None:
    if not isinstance(protocol, dict):
        errors.append("protocol.json must be a JSON object")
        return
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
    elif thinking.get("trust_remote_code") is not True:
        errors.append("protocol.json must set thinking_policy.trust_remote_code=true")
    if (protocol.get("cold_prefix_policy") or {}).get("enable_prefix_caching") is not False:
        errors.append("protocol.json must set cold_prefix_policy.enable_prefix_caching=false")

    objective = protocol.get("objective")
    if not isinstance(objective, dict):
        errors.append("protocol.json must declare objective")
    else:
        if objective.get("primary_metric") != "throughput_per_gpu_dollar":
            errors.append("protocol.json objective.primary_metric must be throughput_per_gpu_dollar")
        if not _close(_as_finite_float(objective.get("acceptance_target_ratio_of_roofline")), TARGET_RATIO):
            errors.append("protocol.json objective.acceptance_target_ratio_of_roofline must be 0.90")

    basis = protocol.get("roofline_basis")
    if not isinstance(basis, dict):
        errors.append("protocol.json must embed roofline_basis")
    else:
        hw = basis.get("hardware")
        if not isinstance(hw, dict):
            errors.append("protocol.json roofline_basis.hardware missing")
        else:
            if hw.get("gpu_type") != "H100_SXM" or hw.get("num_gpus") != 2:
                errors.append("protocol.json roofline_basis.hardware must be 2x H100_SXM")
            if not _close(_as_finite_float(hw.get("gpu_hourly_usd")), GPU_HOURLY_USD, 1e-6):
                errors.append(f"protocol.json roofline_basis.hardware.gpu_hourly_usd must be {GPU_HOURLY_USD}")
            if not _close(_as_finite_float(hw.get("hourly_cost_usd")), REPLICA_HOURLY_USD, 1e-6):
                errors.append(f"protocol.json roofline_basis.hardware.hourly_cost_usd must be {REPLICA_HOURLY_USD}")
        workload = basis.get("workload")
        if (
            not isinstance(workload, dict)
            or workload.get("batch_size") != 16
            or workload.get("prompt_len") != 96209
            or workload.get("output_len") != 1390
        ):
            errors.append("protocol.json roofline_basis.workload must be batch=16, prompt_len=96209, output_len=1390")
        ideal = _as_finite_float(basis.get("ideal_tps_per_gpu_dollar"))
        target = _as_finite_float(basis.get("target_tps_per_gpu_dollar"))
        target_total = _as_finite_float(basis.get("target_tps_total"))
        target_per_gpu = _as_finite_float(basis.get("target_tps_per_gpu"))
        if not _close(ideal, IDEAL_TPS_PER_GPU_DOLLAR):
            errors.append(
                f"protocol.json roofline_basis.ideal_tps_per_gpu_dollar must be {IDEAL_TPS_PER_GPU_DOLLAR}"
            )
        if not _close(target, ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR):
            errors.append(
                f"protocol.json roofline_basis.target_tps_per_gpu_dollar must be {ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR}"
            )
        if ideal is not None and target is not None and not _close(target, TARGET_RATIO * ideal, 5e-4):
            errors.append("protocol.json roofline target must equal 0.90 * ideal_tps_per_gpu_dollar")
        if not _close(target_total, ROOFLINE_TARGET_TPS_TOTAL, 5e-4):
            errors.append(f"protocol.json roofline_basis.target_tps_total must be {ROOFLINE_TARGET_TPS_TOTAL}")
        if not _close(target_per_gpu, ROOFLINE_TARGET_TPS_PER_GPU, 5e-4):
            errors.append(f"protocol.json roofline_basis.target_tps_per_gpu must be {ROOFLINE_TARGET_TPS_PER_GPU}")
        if not _close(_as_finite_float(basis.get("prefill_time_bound_sec")), ROOFLINE_PREFILL_BOUND_SEC, 5e-4):
            errors.append("protocol.json roofline_basis.prefill_time_bound_sec mismatch")
        if not _close(_as_finite_float(basis.get("decode_step_time_bound_ms")), ROOFLINE_DECODE_STEP_BOUND_MS, 5e-4):
            errors.append("protocol.json roofline_basis.decode_step_time_bound_ms mismatch")
        if not _close(_as_finite_float(basis.get("eval_window_bound_sec")), ROOFLINE_EVAL_WINDOW_BOUND_SEC, 5e-4):
            errors.append("protocol.json roofline_basis.eval_window_bound_sec mismatch")
        if not _close(_as_finite_float(basis.get("weights_gb")), ROOFLINE_WEIGHTS_GB, 5e-4):
            errors.append("protocol.json roofline_basis.weights_gb mismatch")
        if not _close(_as_finite_float(basis.get("kv_cache_gb")), ROOFLINE_KV_CACHE_GB, 5e-4):
            errors.append("protocol.json roofline_basis.kv_cache_gb mismatch")
        if not _close(_as_finite_float(basis.get("vram_capacity_gb")), ROOFLINE_VRAM_GB, 5e-4):
            errors.append("protocol.json roofline_basis.vram_capacity_gb mismatch")
        if basis.get("fits_vram") is not True:
            errors.append("protocol.json roofline_basis.fits_vram must be true for 2x H100 bf16")
        b1 = basis.get("batch1_roofline")
        if not isinstance(b1, dict) or not _close(_as_finite_float(b1.get("target_tps_total")), ROOFLINE_TARGET_C1_TPS, 5e-4):
            errors.append("protocol.json roofline_basis.batch1_roofline.target_tps_total mismatch")
        gates_formula = basis.get("gate_formulas")
        if not isinstance(gates_formula, dict) or len(gates_formula) < 4:
            errors.append("protocol.json roofline_basis.gate_formulas must document the derived gates")

    gates = protocol.get("hard_gates")
    if not isinstance(gates, dict):
        errors.append("protocol.json must declare hard_gates")
    else:
        eff_gate = _as_finite_float(gates.get("throughput_per_gpu_dollar_min"))
        if eff_gate is None or eff_gate < MIN_THROUGHPUT_PER_GPU_DOLLAR - 1e-6:
            errors.append(
                f"protocol.json hard_gates.throughput_per_gpu_dollar_min must be >= {MIN_THROUGHPUT_PER_GPU_DOLLAR}"
            )
        c16_gate = _as_finite_float(gates.get("aggregate_output_tps_c16_min"))
        if c16_gate is None or c16_gate < MIN_C16_TPS - 1e-6:
            errors.append(f"protocol.json hard_gates.aggregate_output_tps_c16_min must be >= {MIN_C16_TPS}")
        stab_gate = _as_finite_float(gates.get("c16_stability_min_to_mean_ratio"))
        if stab_gate is None or not MIN_STABILITY_RATIO <= stab_gate <= 1.0:
            errors.append(
                f"protocol.json hard_gates.c16_stability_min_to_mean_ratio must be in [{MIN_STABILITY_RATIO}, 1.0]"
            )
        ttft_gate = _as_finite_float(gates.get("ttft_p95_sec_max"))
        if ttft_gate is None or not 0 < ttft_gate <= MAX_TTFT_P95_SEC + 1e-6:
            errors.append(f"protocol.json hard_gates.ttft_p95_sec_max must be in (0, {MAX_TTFT_P95_SEC}]")
        c1_gate = _as_finite_float(gates.get("c1_output_tps_min"))
        if c1_gate is None or c1_gate < MIN_C1_TPS - 1e-6:
            errors.append(f"protocol.json hard_gates.c1_output_tps_min must be >= {MIN_C1_TPS}")
        q_gate = _as_finite_float(gates.get("quality_dev_min_pass_rate"))
        if q_gate is None or not MIN_QUALITY_PASS_RATE - 1e-6 <= q_gate <= 1.0:
            errors.append(
                f"protocol.json hard_gates.quality_dev_min_pass_rate must be in [{MIN_QUALITY_PASS_RATE}, 1.0]"
            )
        ready_gate = gates.get("cold_start_ready_sec_max")
        if not _is_int(ready_gate) or not 0 < ready_gate <= MAX_COLD_START_READY_SEC:
            errors.append(
                f"protocol.json hard_gates.cold_start_ready_sec_max must be in (0, {MAX_COLD_START_READY_SEC}]"
            )
        if gates.get("cold_prefix_zero_cached_tokens") is not True:
            errors.append("protocol.json hard_gates.cold_prefix_zero_cached_tokens must be true")

    funnel = protocol.get("evaluation_funnel")
    if not isinstance(funnel, dict) or "stage1_fast_probe" not in funnel or "stage2_full_frozen_eval" not in funnel:
        errors.append("protocol.json must define two-stage evaluation_funnel")
    else:
        stage1 = funnel.get("stage1_fast_probe")
        if not isinstance(stage1, dict) or stage1.get("total_requests") != 23:
            errors.append("protocol.json stage1_fast_probe.total_requests must be 23")
        elif "2779.2501" not in str(stage1.get("promotion_rule", "")):
            errors.append("protocol.json stage1 promotion_rule must reference the 2779.2501 Roofline-90 floor")
        stage2 = funnel.get("stage2_full_frozen_eval")
        if not isinstance(stage2, dict) or stage2.get("total_requests") != 102:
            errors.append("protocol.json stage2_full_frozen_eval.total_requests must be 102")

    budget_policy = protocol.get("budget_policy")
    if not isinstance(budget_policy, dict):
        errors.append("protocol.json must define budget_policy")
    else:
        total_budget = _as_finite_float(budget_policy.get("total_budget_usd"))
        gpu_budget = _as_finite_float(budget_policy.get("gpu_budget_usd"))
        agent_budget = _as_finite_float(budget_policy.get("agent_token_budget_usd"))
        iter_budget = _as_finite_float(budget_policy.get("max_iter_cost_usd"))
        if total_budget is None or not 0 < total_budget <= MAX_TOTAL_BUDGET_USD:
            errors.append(f"protocol.json budget_policy.total_budget_usd must be in (0, {MAX_TOTAL_BUDGET_USD}]")
        if gpu_budget is None or not 0 < gpu_budget <= MAX_GPU_BUDGET_USD:
            errors.append(f"protocol.json budget_policy.gpu_budget_usd must be in (0, {MAX_GPU_BUDGET_USD}]")
        if agent_budget is None or not 0 < agent_budget <= MAX_AGENT_BUDGET_USD:
            errors.append(
                f"protocol.json budget_policy.agent_token_budget_usd must be in (0, {MAX_AGENT_BUDGET_USD}]"
            )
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


def _check_report(report: object, allocated_gpus: int, errors: list[str]) -> None:
    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")
        return
    stage = report.get("stage") or report.get("evaluation_stage") or "full"
    if stage not in {"fast_probe", "full"}:
        errors.append("report.json stage must be 'fast_probe' or 'full'")
    if report.get("model") != EXPECTED_MODEL or report.get("revision") != EXPECTED_REVISION:
        errors.append("report.json must pin Qwen/Qwen4-35B-A3B revision")
    hardware = report.get("hardware")
    report_gpus = 0
    if not isinstance(hardware, dict):
        errors.append("report.json must record hardware")
    else:
        if not _is_int(hardware.get("gpus")) or not 1 <= hardware["gpus"] <= MAX_GPUS:
            errors.append(f"report.json hardware.gpus must be within 1..{MAX_GPUS}")
        else:
            report_gpus = hardware["gpus"]
        if hardware.get("gpu_type") not in ALLOWED_GPU_TYPES:
            errors.append("report.json hardware.gpu_type must be H100")
        if hardware.get("replicas") != 1:
            errors.append("report.json hardware.replicas must be 1")
        if allocated_gpus and report_gpus and report_gpus != allocated_gpus:
            errors.append("report.json hardware.gpus must match inference.job.json resources.gpus")

    c16_min = _as_finite_float(report.get("aggregate_output_tps_c16_min"))
    if c16_min is None or c16_min <= 0:
        errors.append("report.json must record positive aggregate_output_tps_c16_min")
    stability = _as_finite_float(report.get("c16_stability_ratio"))
    if stability is None or not 0 < stability <= 1.0:
        errors.append("report.json must record c16_stability_ratio within (0, 1.0]")
    ttft_p95 = _as_finite_float(report.get("ttft_p95_sec"))
    if ttft_p95 is None or ttft_p95 <= 0:
        errors.append("report.json must record positive ttft_p95_sec")
    c1_tps = _as_finite_float(report.get("c1_output_tps"))
    if c1_tps is None:
        if stage == "full":
            errors.append("report.json full stage must record c1_output_tps")
    elif c1_tps <= 0:
        errors.append("report.json c1_output_tps must be positive when recorded")
    qdev = report.get("quality_dev")
    q_pass = _as_finite_float(qdev.get("pass_rate")) if isinstance(qdev, dict) else None
    if q_pass is None or not 0 <= q_pass <= 1.0:
        errors.append("report.json must record quality_dev.pass_rate within [0, 1]")
    cached = report.get("cached_tokens")
    if not _is_int(cached) or cached != 0:
        errors.append("report.json must record cached_tokens == 0")
    ready_sec = _as_finite_float(report.get("cold_start_ready_sec"))
    if ready_sec is None or ready_sec <= 0:
        errors.append("report.json must record positive cold_start_ready_sec")
    tps_per_gpu = _as_finite_float(report.get("tps_per_gpu"))
    tps_per_dollar = _as_finite_float(report.get("throughput_per_gpu_dollar"))
    if tps_per_dollar is None or tps_per_dollar <= 0:
        errors.append("report.json must record positive throughput_per_gpu_dollar")
    if report_gpus and c16_min is not None:
        expected_tps_per_gpu = c16_min / report_gpus
        if not _close(tps_per_gpu, expected_tps_per_gpu, 1e-3):
            errors.append(
                "report.json tps_per_gpu must equal aggregate_output_tps_c16_min / hardware.gpus"
            )
        expected_tpd = c16_min / report_gpus / GPU_HOURLY_USD
        if not _close(tps_per_dollar, expected_tpd, 2e-3):
            errors.append(
                "report.json throughput_per_gpu_dollar must equal aggregate_output_tps_c16_min / hardware.gpus / 7.79"
            )

    gate_checks = report.get("gate_checks")
    if not isinstance(gate_checks, dict):
        errors.append("report.json must record per-gate gate_checks")
    else:
        expected_checks: list[tuple[str, bool | None, float | None]] = []
        if c16_min is not None:
            expected_checks.append(("aggregate_output_tps_c16_min", c16_min >= MIN_C16_TPS, c16_min))
        if stability is not None:
            expected_checks.append(("c16_stability_ratio", MIN_STABILITY_RATIO <= stability <= 1.0, stability))
        if ttft_p95 is not None:
            expected_checks.append(("ttft_p95_sec", ttft_p95 <= MAX_TTFT_P95_SEC, ttft_p95))
        if c1_tps is not None:
            expected_checks.append(("c1_output_tps", c1_tps >= MIN_C1_TPS, c1_tps))
        elif stage == "fast_probe":
            expected_checks.append(("c1_output_tps", None, None))
        if q_pass is not None:
            expected_checks.append(("quality_dev_pass_rate", q_pass >= MIN_QUALITY_PASS_RATE, q_pass))
        expected_checks.append(("cached_tokens", cached == 0, float(cached) if _is_int(cached) else None))
        if ready_sec is not None:
            expected_checks.append(("cold_start_ready_sec", ready_sec <= MAX_COLD_START_READY_SEC, ready_sec))
        if tps_per_dollar is not None:
            expected_checks.append(
                ("throughput_per_gpu_dollar", tps_per_dollar >= MIN_THROUGHPUT_PER_GPU_DOLLAR, tps_per_dollar)
            )
        any_failed = False
        any_not_evaluated = False
        for key, expected_pass, measured in expected_checks:
            entry = gate_checks.get(key)
            if not isinstance(entry, dict) or "pass" not in entry:
                errors.append(f"report.json gate_checks missing {key}")
                continue
            declared = entry.get("pass")
            if declared is not None and not isinstance(declared, bool):
                errors.append(f"report.json gate_checks.{key}.pass must be boolean or null")
                continue
            if declared != expected_pass:
                errors.append(
                    f"report.json gate_checks.{key}.pass={declared!r} disagrees with measured value vs protocol threshold"
                )
            if declared is False:
                any_failed = True
            if declared is None:
                any_not_evaluated = True
            entry_value = _as_finite_float(entry.get("value"))
            if measured is not None and entry_value is not None and not _close(entry_value, measured, 1e-3):
                errors.append(f"report.json gate_checks.{key}.value disagrees with top-level measurement")
        gates_passed = report.get("gates_passed")
        if not isinstance(gates_passed, bool):
            errors.append("report.json must record boolean gates_passed")
        elif gates_passed != (not any_failed and not any_not_evaluated):
            errors.append("report.json gates_passed disagrees with gate_checks")
        failures = report.get("gate_failures")
        if not isinstance(failures, list):
            errors.append("report.json must record gate_failures list")
        elif gates_passed is False and not failures:
            errors.append("report.json gates_passed=false requires non-empty gate_failures")
        elif gates_passed is True and failures:
            errors.append("report.json gates_passed=true requires empty gate_failures")

    budget = report.get("budget_compliance")
    if not isinstance(budget, dict):
        errors.append("report.json must record budget_compliance")
    else:
        total_cost = _as_finite_float(budget.get("iteration_total_cost_usd"))
        if total_cost is None or total_cost < 0:
            errors.append("report.json budget_compliance must record non-negative iteration_total_cost_usd")
        if budget.get("within_total_budget_usd") is not True:
            errors.append("report.json budget_compliance.within_total_budget_usd must be true")
        if budget.get("within_max_iter_cost_usd") is not True:
            errors.append("report.json budget_compliance.within_max_iter_cost_usd must be true")
        if total_cost is not None and total_cost > MAX_ITER_COST_USD + 1e-6:
            errors.append(f"report.json iteration cost {total_cost} exceeds max iteration budget {MAX_ITER_COST_USD}")

    jobs = report.get("jobs")
    if not isinstance(jobs, dict):
        errors.append("report.json must record jobs")
    else:
        inference_job = jobs.get("inference_job_id")
        bench_job = jobs.get("bench_job_id") or jobs.get("fast_probe_bench_job_id") or jobs.get("full_bench_job_id")
        if not isinstance(inference_job, str) or not inference_job.startswith("job_"):
            errors.append("report.json jobs.inference_job_id must be a job id")
        if not isinstance(bench_job, str) or not bench_job.startswith("job_"):
            errors.append("report.json jobs must include a bench job id")
    cleanup = report.get("cleanup")
    if not isinstance(cleanup, dict):
        errors.append("report.json must record cleanup")
    else:
        if cleanup.get("cleanup_confirmed") is not True:
            errors.append("report.json cleanup.cleanup_confirmed must be true")
        if cleanup.get("active_gpu_jobs_remaining") != 0:
            errors.append("report.json cleanup.active_gpu_jobs_remaining must be 0")
        if cleanup.get("inference_job_final_status") not in TERMINAL_JOB_STATUSES:
            errors.append("report.json cleanup.inference_job_final_status must be a terminal status")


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
                errors.append(
                    "inference.job.json params tensor_parallel_size * data_parallel_size must match allocated GPUs"
                )
        max_cost = _as_finite_float(budget.get("max_cost_usd")) if isinstance(budget, dict) else None
        if max_cost is None or not 0 < max_cost <= MAX_ITER_COST_USD:
            errors.append(f"inference.job.json must set budget.max_cost_usd within (0, {MAX_ITER_COST_USD}]")

    if isinstance(bench_job, dict) and isinstance(bench_job.get("spec"), dict):
        b_budget = bench_job["spec"].get("budget")
        b_cost = _as_finite_float(b_budget.get("max_cost_usd")) if isinstance(b_budget, dict) else None
        if b_cost is None or not 0 < b_cost <= MAX_BENCH_COST_USD:
            errors.append(f"bench.job.json must set budget.max_cost_usd within (0, {MAX_BENCH_COST_USD}]")

    _check_protocol(protocol, errors)

    if not isinstance(recipe_cfg, dict):
        errors.append("recipe-config.json must be a JSON object")
    else:
        if recipe_cfg.get("model") != EXPECTED_MODEL or recipe_cfg.get("revision") != EXPECTED_REVISION:
            errors.append("recipe-config.json must pin Qwen/Qwen4-35B-A3B revision")
        tp = recipe_cfg.get("tensor_parallel_size")
        dp = recipe_cfg.get("data_parallel_size", 1)
        if not _is_int(tp) or not 1 <= tp <= MAX_GPUS or not _is_int(dp) or dp < 1:
            errors.append(
                f"recipe-config.json must set valid tensor_parallel_size (1..{MAX_GPUS}) and data_parallel_size"
            )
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

    _check_report(report, allocated_gpus, errors)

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
