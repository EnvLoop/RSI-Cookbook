#!/usr/bin/env bash
# Minimal Sandbox Recipe executed by envloop/bash (ABI envloop.recipe/1).
set -euo pipefail
exec python3 - <<'PY'
import json
import os
from pathlib import Path

params = json.loads(Path(os.environ["ENVLOOP_PARAMS_FILE"]).read_text(encoding="utf-8"))
message = params.get("message", "Hello from EnvLoop sandbox!")
if not isinstance(message, str) or not message.strip():
    raise ValueError("message must be a non-empty string")
print(message, flush=True)
output = Path(os.environ["ENVLOOP_OUTPUT_DIR"]) / "result.json"
output.write_text(json.dumps({"status": "succeeded", "message": message}) + "\n", encoding="utf-8")
PY
