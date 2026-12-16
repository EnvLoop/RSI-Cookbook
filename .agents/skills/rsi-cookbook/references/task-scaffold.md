# Harbor RSI Task Scaffold Reference

Use these canonical templates when creating a new task under `tasks/<slug>/` so it works identically in Harbor containers and locally via `rsi-cookbook stage|verify` (including `rsi-agent` workspaces).

## Directory Layout

```text
tasks/<slug>/
├── task.toml
├── instruction.md
├── environment/
│   ├── Dockerfile
│   └── <templates & synthetic fixtures>
├── solution/
│   ├── solve.sh          # chmod +x
│   ├── <workflow scripts>
│   ├── rsi_loop/README.md
│   └── trajectories/README.md
└── tests/
    ├── Dockerfile
    ├── test.sh           # chmod +x
    └── verify.py
```

> Do **not** add a `README.md` at `tasks/<slug>/README.md`. Keep `task.toml`, `instruction.md`, and `environment/` completely free of winning optimization hints or historical reference scores so `--blind` evaluation stays leak-free.

## `task.toml`

```toml
schema_version = "1.4"
artifacts = [
  { source = "/output", destination = "<artifact-subdir>" },
]

[task]
name = "envloop/<slug>"
version = "0.1.0"
description = "<concise one-line description>"
authors = [
  { name = "EnvLoop" },
]
keywords = ["rsi", "<job-type>", "<domain>"]

[metadata]
difficulty = "medium"          # easy | medium | hard
taxonomy = ["code/shell/command-exec"]
rsi_domain = "ai-model"        # ai-agent | ai-data | ai-model

[environment]
os = "linux"
cpus = 2
memory_mb = 4096
storage_mb = 20480
gpus = 0
build_timeout_sec = 300.0
network_mode = "public"

[agent]
timeout_sec = 3600.0

[verifier]
timeout_sec = 180.0
environment_mode = "separate"

[rsi_loop]
schema_version = "rsi-loop.task/v1"
job_types = ["train"]          # bench | sandbox | train | inference
runner = "envloop/bash"
recipes = ["envloop/<recipe-name>"]
spec_templates = ["environment/<template-file>"]

[rsi_loop.compute]
cpus = 8
memory_mb = 65536
storage_mb = 153600
gpus = 1
gpu_types = ["H100", "H200"]

[rsi_loop.budget]
deadline_sec = 2400
max_cost_usd = 10.0
# For multi-iteration infra/serving RSI tasks, also bound GPU + agent tokens, per-iter cost, and idle stop:
# gpu_budget_usd = 50.0
# agent_token_budget_usd = 10.0
# max_iter_cost_usd = 12.0
# per_iter_timeout_sec = 1500
# idle_stop_sec = 300
```

## `environment/Dockerfile`

```dockerfile
FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
ENV RSI_TASK_NAME="envloop/<slug>" \
    RSI_ENV_DIR="/workspace/environment" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
RUN mkdir -p /workspace/environment /output
COPY <template-files> /workspace/environment/
```

Never copy `solution/` or `tests/` into the agent image.

## `solution/solve.sh`

```bash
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

# Run offline preparation by default; gate billable execution behind explicit RSI_CONFIRM_PAID=1.
```

## `tests/Dockerfile` & `tests/test.sh`

```dockerfile
FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
COPY . /tests/
RUN chmod +x /tests/test.sh
```

```bash
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$SCRIPT_DIR/verify.py" \
  --output-dir "${RSI_OUTPUT_DIR:-/output}" \
  --verifier-log-dir "${RSI_VERIFIER_LOG_DIR:-/logs/verifier}"
```

## `tests/verify.py`

```python
"""Verifier for envloop/<slug> deliverables in /output."""

import argparse
import json
from pathlib import Path
from typing import Any


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    # Validate immutable invariants and outcome gates without importing candidate code
    # or hardcoding the reference solution's internal optimization flags.
    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    _write_atomic(
        args.verifier_log_dir / "reward-report.json",
        {"task": "envloop/<slug>", "status": "completed", "reward": reward, "errors": errors},
    )
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
```

## `ENVLOOP_*` Credential Resolution & Secret Hygiene in Live Scripts

- **Open-source iron law**: Never hardcode AK/SK, API keys, tokens, presigned URLs, internal endpoints, or real workspace/project IDs in any tracked template, fixture, script, or curated report. Always use placeholders (`YOUR_PROJECT_API_KEY`, `YOUR_WORKSPACE_ID`, `https://platform.example.com/api`) and `secret_params`.
- Prefer `rsi_cookbook.cli.resolve_envloop_env(env_name, cli_home=..., require_prod_origin=...)` when `rsi_cookbook` is installed, or mirror its atomic fallback rule in standalone scripts:
  - Accept `--env active` alongside `local` / `staging` / `prod`.
  - When `--env <name>` is not `active`: use `ENVLOOP_<NAME>_*` if all four variables (`BASE_URL`, `API_KEY`, `WORKSPACE_ID`, `PROJECT_ID`) are set; fall back to generic `ENVLOOP_*` if none of the scoped variables are set; raise `ValueError` if only a subset of scoped variables are set.
