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

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

SETTINGS_PATH="${RSI_SETTINGS_FILE:-}"
if [[ -z "$SETTINGS_PATH" ]]; then
  SETTINGS_PATH="$TMP_DIR/settings.toml"
  sed 's/REPLACE_WITH_PUBLISHED_40_HEX_COMMIT/0123456789abcdef0123456789abcdef01234567/' \
    "$ENV_DIR/settings.example.toml" > "$SETTINGS_PATH"
fi

PREP_DIR="$TMP_DIR/prepared"
python3 -B "$SCRIPT_DIR/prepare.py" --config "$SETTINGS_PATH" --output "$PREP_DIR"
cp "$PREP_DIR/profile.json" "$OUTPUT_DIR/profile.json"
cp "$PREP_DIR/request.json" "$OUTPUT_DIR/request.json"

python3 -B - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
request = json.loads((out / "request.json").read_text(encoding="utf-8"))
report = {
    "task": "envloop/bench-codex-rollout-harbor",
    "mode": "prepared",
    "status": "succeeded",
    "profile": profile["name"],
    "runner": profile["runner"],
    "request_id": request["request_id"],
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
