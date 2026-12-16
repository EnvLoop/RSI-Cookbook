#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

python3 -B "$SCRIPT_DIR/run.py" --plan > "$OUTPUT_DIR/plan.json"
python3 -B "$SCRIPT_DIR/dataset1.py" --show-settings --train-profile "${RSI_TRAIN_PROFILE:-h200-4}" > "$OUTPUT_DIR/train-profile.json"

if [[ "${RSI_CONFIRM_PAID:-0}" == "1" ]]; then
  LIVE_OUT="$OUTPUT_DIR/live-run"
  TARGET_ENV="${RSI_ENV:-}"
  if [[ -z "$TARGET_ENV" ]]; then
    if [[ -n "${ENVLOOP_PROD_BASE_URL:-}${ENVLOOP_PROD_API_KEY:-}${ENVLOOP_PROD_WORKSPACE_ID:-}${ENVLOOP_PROD_PROJECT_ID:-}" ]]; then
      TARGET_ENV="prod"
    else
      TARGET_ENV="active"
    fi
  fi
  python3 -B "$SCRIPT_DIR/run.py" \
    --env "$TARGET_ENV" \
    --output "$LIVE_OUT" \
    --confirm-paid
  cp "$LIVE_OUT/report.json" "$OUTPUT_DIR/report.json"
else
  python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
profile = json.loads((out / "train-profile.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/train-qwen38-27b-caxworld-lora-sft-swift-vllm",
    "mode": "prepared",
    "status": "prepared",
    "plan": plan,
    "train_profile": profile.get("profile"),
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
fi
