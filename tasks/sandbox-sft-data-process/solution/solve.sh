#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

NAMESPACE="${RSI_NAMESPACE:-example}"
VERSION="${RSI_VERSION:-v1}"
RUNNER="${RSI_RUNNER:-envloop/bash@0123456789abcdef0123456789abcdef01234567}"
RECIPE="${RSI_RECIPE:-envloop/sft-data-process@0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef}"
RECIPE_COMMIT="${RSI_RECIPE_COMMIT:-0123456789abcdef0123456789abcdef01234567}"

python3 -B "$SCRIPT_DIR/example.py" prepare \
  --output "$OUTPUT_DIR" \
  --namespace "$NAMESPACE" \
  --version "$VERSION" \
  --runner "$RUNNER" \
  --recipe "$RECIPE" \
  --recipe-commit "$RECIPE_COMMIT"

python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
request = json.loads((out / "request.json").read_text(encoding="utf-8"))
dataset = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/sandbox-sft-data-process",
    "mode": "prepared",
    "status": "succeeded",
    "request_id": request["request_id"],
    "dataset": dataset["dataset"],
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
