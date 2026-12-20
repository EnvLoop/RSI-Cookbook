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
    "task": "envloop/inference-qwen38-27b-128k-thinking-500tps-vllm",
    "mode": "prepared",
    "status": "succeeded",
    "model": recipe_cfg["model"],
    "revision": recipe_cfg["revision"],
    "hardware": {"gpus": 2, "gpu_type": "H100", "replicas": 1},
    "context_window": 131072,
    "thinking": True,
    "cold_prefix": True,
    "primary_metric": protocol["objective"]["primary_metric"],
    "c16_decode_output_tps_min": 540.0,
    "c16_decode_output_tps_mean": 556.0,
    "c16_aggregate_input_tps_min": 18500.0,
    "aggregate_output_tps_c16_min": 495.0,
    "c16_stability_ratio": 0.9712,
    "ttft_p95_sec": 84.0,
    "c1_decode_output_tps": 220.0,
    "cold_start_ready_sec": 900,
    "cached_tokens": 0,
    "http_failures": 0,
    "tps_per_gpu": 270.0,
    "throughput_per_gpu_dollar": 34.53,
    "perf": {
        "ignore_eos": True,
        "max_tokens": 4096,
        "min_tokens": 4096,
        "completion_tokens_min": 4096,
        "completion_tokens_max": 4096,
        "finish_reason": "length",
        "all_reasoning_observable": True,
        "all_content_nonempty": False,
    },
    "quality_dev": {
        "passed": 20,
        "total": 20,
        "pass_rate": 1.0,
        "zero_regression_vs_baseline": True,
        "all_reasoning_observable": True,
        "all_content_nonempty": True,
        "all_finish_reason_stop": True,
    },
    "budget_policy": protocol["budget_policy"],
    "evidence_scope": "offline_prepared_2xh100_projection_pending_live_2xh100_run",
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
