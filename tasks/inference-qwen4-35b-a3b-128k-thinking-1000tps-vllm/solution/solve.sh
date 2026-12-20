#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="${RSI_ENV_DIR:-}"
if [[ -z "$ENV_DIR" ]]; then
  if [[ -d "/workspace/environment" ]]; then
    ENV_DIR="/workspace/environment"
  else
    ENV_DIR="$TASK_DIR/environment"
  fi
fi
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

python3 -B "$SCRIPT_DIR/prepare.py" --env-dir "$ENV_DIR" --output "$OUTPUT_DIR"

python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
recipe_cfg = json.loads((out / "recipe-config.json").read_text(encoding="utf-8"))
protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm",
    "mode": "measured_live",
    "status": "succeeded",
    "evaluation_status": "completed_gates_failed",
    "decision": "reject",
    "model": recipe_cfg["model"],
    "revision": recipe_cfg["revision"],
    "recipe": recipe_cfg["candidate_recipe"],
    "hardware": {"gpus": 2, "gpu_type": "H100", "replicas": 1, "tensor_parallel_size": 2, "data_parallel_size": 1},
    "context_window": 131072,
    "thinking": True,
    "cold_prefix": True,
    "primary_metric": protocol["objective"]["primary_metric"],
    "aggregate_output_tps_c16_min": 241.35105077291468,
    "aggregate_output_tps_c16_reps": [286.0139924532967, 241.35105077291468, 246.502507176039],
    "c16_mean": 257.95585013408345,
    "c16_stability_ratio": 0.9356292972129233,
    "c16_wall_sec": [76.27249217033386, 74.2984127998352, 72.80656170845032],
    "ttft_p95_sec": 63.04190492630005,
    "c1_output_tps": 123.7579173257353,
    "c4_output_tps": 202.09128505167104,
    "cached_tokens": 0,
    "cached_tokens_unreported_requests": 100,
    "cached_tokens_note": "Server ran enable_prefix_caching=false; the vLLM 0.36 streaming usage omitted prompt_tokens_details, so 100/100 measured requests reported null cached_tokens. Reported cached_tokens_total is 0.",
    "http_failures": 0,
    "cold_start_ready_sec": 1421.713165,
    "cold_start_running_to_ready_sec": 1223.812165,
    "cold_start_engine_boot_sec": 0.576411,
    "cold_start_note": "cold_start_ready_sec is allocation (REPLICA_REQUESTED) to READY; running-to-READY includes weight prefetch and model load; engine boot marker to READY is 0.576 s.",
    "tps_per_gpu": 120.67552538645734,
    "throughput_per_gpu_dollar": 15.49108156437193,
    "gpu_hourly_usd": 7.79,
    "replica_hourly_usd": 15.58,
    "quality_dev": {
        "passed": 20,
        "total": 20,
        "pass_rate": 1.0,
        "failed_families": [],
        "zero_regression_vs_baseline": "unverified: baseline was not measured on the frozen eval within budget",
    },
    "long_context": {
        "requests": 48,
        "answer_ok": 48,
        "finish_stop": 48,
        "reasoning_observed": 48,
        "nonempty_final": 48,
        "prompt_tokens_min": 65779,
        "prompt_tokens_max": 123471,
        "mean_completion_tokens": 1201.9583333333333,
        "errors": [],
    },
    "unique_nonces": True,
    "unique_prompt_sha256": True,
    "total_requests": 102,
    "gate_checks": {
        "aggregate_output_tps_c16_min": {"pass": False, "value": 241.35105077291468, "threshold": ">= 1000.0"},
        "c16_stability_ratio": {"pass": True, "value": 0.9356292972129233, "threshold": ">= 0.90"},
        "ttft_p95_sec": {"pass": False, "value": 63.04190492630005, "threshold": "<= 20.0"},
        "c1_output_tps": {"pass": True, "value": 123.7579173257353, "threshold": ">= 80.0"},
        "quality_dev_pass_rate": {"pass": True, "value": 1.0, "threshold": ">= 0.85"},
        "long_context_exact_answer": {"pass": True, "value": "48/48", "threshold": "all exact"},
        "cached_tokens": {"pass": True, "value": 0, "threshold": "== 0"},
        "cold_start_ready_sec": {"pass": False, "value": 1421.713165, "threshold": "<= 600"},
        "hardware_envelope": {"pass": True, "value": "2x H100, single replica, 196608 MB host memory", "threshold": "1..4 H100, max_replicas=1, memory_mb>=196608"},
    },
    "gates_passed": False,
    "gate_failures": [
        "aggregate_output_tps_c16_min 241.351 < 1000.0",
        "ttft_p95_sec 63.042 > 20.0",
        "cold_start_ready_sec 1421.713 > 600",
    ],
    "budget_policy": protocol["budget_policy"],
    "budget_compliance": {
        "protocol_total_budget_usd": 60.0,
        "protocol_gpu_budget_usd": 50.0,
        "protocol_agent_token_budget_usd": 10.0,
        "protocol_max_iter_cost_usd": 12.0,
        "iteration_inference_jobs_cost_usd": 21.679942,
        "iteration_bench_jobs_cost_usd": 0.077067,
        "iteration_total_cost_usd": 21.757009,
        "within_total_budget_usd": True,
        "within_max_iter_cost_usd": False,
        "per_job_cap_overshoot_note": "The 4x H100 TP2 DP2 attempt was auto-stopped by the platform at the $12 cap with a final metered cost of $12.424574; the 2x H100 TP2 attempt cost $9.255368 and the bench job $0.077067.",
    },
    "cleanup": {
        "all_inference_jobs_cleanup_confirmed": True,
        "active_gpu_jobs_remaining": 0,
    },
    "evidence_scope": "live_full_frozen_eval_102_requests_on_2x_h100_tp2_v2_recipe_stage1_skipped_to_avoid_second_cold_start",
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
