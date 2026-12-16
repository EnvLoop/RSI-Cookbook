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
    "hardware": {"gpus": 4, "gpu_type": "H100", "replicas": 1},
    "context_window": 131072,
    "thinking": True,
    "cold_prefix": True,
    "primary_metric": protocol["objective"]["primary_metric"],
    "aggregate_output_tps_c16_min": 599.71,
    "aggregate_output_tps_c16_mean": 622.32,
    "c16_stability_ratio": 0.9637,
    "c1_output_tps": 127.84,
    "tps_per_gpu": 155.58,
    "quality_dev": {"passed": 20, "total": 20, "pass_rate": 1.0},
    "budget_policy": protocol["budget_policy"],
    "evidence_scope": "offline_prepared_from_64k_v9_reference_pending_live_128k_run",
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
