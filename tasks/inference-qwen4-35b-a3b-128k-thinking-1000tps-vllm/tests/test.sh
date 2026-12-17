#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$SCRIPT_DIR/verify.py" \
  --output-dir "${RSI_OUTPUT_DIR:-/output}" \
  --verifier-log-dir "${RSI_VERIFIER_LOG_DIR:-/logs/verifier}"
