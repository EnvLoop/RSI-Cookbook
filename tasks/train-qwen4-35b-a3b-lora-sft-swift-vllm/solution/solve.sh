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

if [[ -n "${RSI_WORKFLOW_CONFIG:-}" ]]; then
  python3 -B "$SCRIPT_DIR/run.py" --env active --config "$RSI_WORKFLOW_CONFIG" \
    --environment "$ENV_DIR" --output "$OUTPUT_DIR/live" --execute
  exit
fi

if [[ -n "${RSI_WORKFLOW_JSON:-}" ]]; then
  python3 -B "$SCRIPT_DIR/run.py" --env active \
    --environment "$ENV_DIR" --output "$OUTPUT_DIR/live" --execute
  exit
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

PREP_DIR="$TMP_DIR/qwen4"
python3 -B "$SCRIPT_DIR/prepare.py" --output "$PREP_DIR"

mkdir -p "$OUTPUT_DIR/dataset"
cp "$PREP_DIR/dataset.json" "$OUTPUT_DIR/dataset.json"
cp "$PREP_DIR/dataset/records.jsonl" "$OUTPUT_DIR/dataset/records.jsonl"
cp "$ENV_DIR/train.job.json" "$OUTPUT_DIR/train.job.json"
cp "$ENV_DIR/inference.job.json" "$OUTPUT_DIR/inference.job.json"

python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
dataset = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm",
    "mode": "prepared",
    "status": "prepared",
    "dataset": dataset["dataset"],
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
