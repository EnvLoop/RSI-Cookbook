#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

python3 -B "$SCRIPT_DIR/run.py" --plan > "$OUTPUT_DIR/plan.json"

if [[ "${RSI_CONFIRM_PAID:-0}" == "1" && -n "${RSI_ASSETS_CONFIG:-}" ]]; then
  RUN_OUT="$OUTPUT_DIR/live-run"
  TARGET_ENV="${RSI_ENV:-}"
  if [[ -z "$TARGET_ENV" ]]; then
    if [[ -n "${ENVLOOP_LOCAL_BASE_URL:-}${ENVLOOP_LOCAL_API_KEY:-}${ENVLOOP_LOCAL_WORKSPACE_ID:-}${ENVLOOP_LOCAL_PROJECT_ID:-}" ]]; then
      TARGET_ENV="local"
    else
      TARGET_ENV="active"
    fi
  fi
  python3 -B "$SCRIPT_DIR/run.py" \
    --env "$TARGET_ENV" \
    --config "$RSI_ASSETS_CONFIG" \
    --confirm-paid \
    --max-cost-usd "${RSI_MAX_COST_USD:-10}" \
    --output "$RUN_OUT"
  cp "$RUN_OUT/report.json" "$OUTPUT_DIR/report.json"
else
  python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/train-qwen35-0-8b-lora-sft-swift",
    "mode": "prepared",
    "status": "prepared",
    "plan": plan,
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
fi
