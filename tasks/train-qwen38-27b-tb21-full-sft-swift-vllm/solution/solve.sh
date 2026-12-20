#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

python3 -B "$SCRIPT_DIR/run.py" --plan --train-shape "${RSI_TRAIN_SHAPE:-h200-8}" > "$OUTPUT_DIR/plan.json"
python3 -B "$SCRIPT_DIR/run.py" --show-data-recipe > "$OUTPUT_DIR/data-recipe.json"
python3 -B "$SCRIPT_DIR/run.py" --show-train-profile --train-shape "${RSI_TRAIN_SHAPE:-h200-8}" > "$OUTPUT_DIR/train-profile.json"

python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
profile = json.loads((out / "train-profile.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/train-qwen38-27b-tb21-full-sft-swift-vllm",
    "mode": "prepared",
    "status": "prepared",
    "plan": plan,
    "train_profile": profile.get("profile"),
    "cleanup_errors": [],
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
