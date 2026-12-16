#!/usr/bin/env bash
set -euo pipefail
exec python3 -B /tests/verify.py \
  --output-dir "${RSI_OUTPUT_DIR:-/output}" \
  --verifier-log-dir "${RSI_VERIFIER_LOG_DIR:-/logs/verifier}"
