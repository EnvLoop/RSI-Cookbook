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

python3 -B - "$OUTPUT_DIR" "$SCRIPT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
solution_dir = Path(sys.argv[2])
recipe_cfg = json.loads((out / "recipe-config.json").read_text(encoding="utf-8"))
protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
run_report = json.loads((solution_dir / "rsi_loop/runs/iter1-2xh100-tp2-fp8-opt1/report.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm",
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
    "aggregate_output_tps_c16_min": 499.6035501367247,
    "aggregate_output_tps_c16_reps": [544.4955683270557, 499.6035501367247, 507.9658144203666],
    "c16_mean": 517.354977628049,
    "c16_stability_ratio": 0.9656881092113766,
    "c16_wall_sec": [35.177513122558594, 34.33522439002991, 34.39010953903198],
    "ttft_p95_sec": 27.602790355682373,
    "c1_output_tps": 205.1250075532819,
    "c4_output_tps": 412.37158527802796,
    "cached_tokens": 0,
    "cached_tokens_unreported_requests": 100,
    "cached_tokens_note": "Server ran enable_prefix_caching=false; streaming usage omitted prompt_tokens_details on 100/100 requests, so cached_tokens_total is reported as 0.",
    "cold_start_ready_sec": 692.240583,
    "cold_start_note": "REPLICA_REQUESTED (2026-12-20T03:13:37.181828Z) to first READY (2026-12-20T03:25:09.422411Z).",
    "tps_per_gpu": 249.80177506836236,
    "throughput_per_gpu_dollar": 32.066980111471416,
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
        "prompt_tokens_min": 65730,
        "prompt_tokens_max": 123235,
        "mean_completion_tokens": 1120.3541666666667,
        "errors": [],
    },
    "unique_nonces": True,
    "unique_prompt_sha256": True,
    "total_requests": 102,
    "gate_checks": {
        "aggregate_output_tps_c16_min": {"pass": False, "value": 499.6035501367247, "threshold": ">= 500.0"},
        "c16_stability_ratio": {"pass": True, "value": 0.9656881092113766, "threshold": "in [0.90, 1.0]"},
        "ttft_p95_sec": {"pass": True, "value": 27.602790355682373, "threshold": "<= 40.0"},
        "c1_output_tps": {"pass": True, "value": 205.1250075532819, "threshold": ">= 80.0"},
        "quality_dev_pass_rate": {"pass": True, "value": 1.0, "threshold": ">= 0.85"},
        "long_context_exact_answer": {"pass": True, "value": "48/48", "threshold": "all exact"},
        "cached_tokens": {"pass": True, "value": 0, "threshold": "== 0"},
        "cold_start_ready_sec": {"pass": True, "value": 692.240583, "threshold": "<= 1200"},
        "hardware_envelope": {"pass": True, "value": "2x H100, single replica, 196608 MB host memory", "threshold": "1..2 H100, max_replicas=1, memory_mb>=131072"},
    },
    "gates_passed": False,
    "gate_failures": ["aggregate_output_tps_c16_min 499.604 < 500.0"],
    "budget_policy": protocol["budget_policy"],
    "budget_compliance": {
        "protocol_total_budget_usd": 40.0,
        "protocol_gpu_budget_usd": 30.0,
        "protocol_agent_token_budget_usd": 10.0,
        "protocol_max_iter_cost_usd": 10.0,
        "iteration_inference_jobs_cost_usd": 9.575745,
        "iteration_bench_jobs_cost_usd": 0.084133,
        "iteration_total_cost_usd": 9.630945,
        "within_total_budget_usd": True,
        "within_max_iter_cost_usd": True,
    },
    "jobs": {
        "inference_job_id": "job_01MA8Q18W05D7EBBPC5QF3NA22",
        "fast_probe_bench_job_id": "job_01MA8QSFJ2MBVP1EYN0R381BP9",
        "full_bench_job_id": "job_01MA8R04AXBAT04P9JHTYK1CNW",
    },
    "cleanup": {
        "inference_job_final_status": "cancelled",
        "service_status": "DELETED",
        "cleanup_confirmed": True,
        "active_gpu_jobs_remaining": 0,
    },
    "evidence_scope": "live_full_frozen_eval_102_requests_on_2x_h100_tp2_fp8_kv_mtp2; primary acceptance 32 met, C16 floor missed by 0.396 tok/s; see rsi_loop/reports/performance.md",
    "source_report": run_report.get("gate_checks"),
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
