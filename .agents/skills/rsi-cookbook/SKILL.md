---
name: rsi-cookbook
description: Use when running, verifying, modifying, or authoring Harbor-formatted RSI tasks, shared `rsi_cookbook` utilities, or tutorials in RSI-Cookbook—including direct non-Harbor execution and development inside an `rsi-agent` workspace.
---

# RSI-Cookbook Development & Execution Guide

Use this skill when working inside **RSI-Cookbook** (as an operator, developer, or `rsi-agent` subagent) to discover, stage, execute, verify, or author Harbor-formatted RSI tasks built on EnvLoop.

Always read [AGENTS.md](../../../AGENTS.md) and [README.md](../../../README.md) for current repository rules and the task index.

## 0. Iron Law: Open-Source Information Security (Non-Negotiable)

**`RSI-Cookbook` is a public open-source repository.** Zero sensitive information may ever be leaked into tracked files, git history, diffs, commits, PRs, issues, logs, fixtures, or curated trajectories/reports.

### Strictly Forbidden (Never Commit, Print, Echo, or Paste)

1. **Credentials, AK/SK, and Tokens**: Never write or expose any API key, Access Key (`AK`), Secret Key (`SK`), bearer token, session cookie, password, or private key—including `ENVLOOP_API_KEY`, `ENVLOOP_*_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `HF_TOKEN`, GitHub tokens, cloud/R2/S3 AK/SK (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `R2_*`), `.env`, `.env.local`, `.env.prod`, `.dev.vars`, or `~/.envloop/` contents.
2. **Presigned / Signed URLs & Private Endpoints**: Never commit presigned R2/S3/GCS URLs (`X-Amz-Signature`, `Signature=`, temporary download/upload tokens), internal/private deployment hostnames, internal IPs, staging/dev tunnels, or private registry credentials.
3. **Real Tenant, Customer & Private Data**: Never commit real `workspace_id` / `project_id` values tied to private accounts, user emails, private billing/ledger outputs, unredacted live run receipts, or real customer datasets/screenshots/trajectories.

### Mandatory Hygiene Rules

- **Env vars & secret bindings only**: Reference environment variables (e.g. `$ENVLOOP_API_KEY`) or `secret_params = ["model_api_key"]` without printing, echoing, or persisting secret values into `profile.json`, `request.json`, `report.json`, `stage.json`, or stdout/stderr.
- **Placeholders & synthetic data only**: All committed templates, READMEs, unit tests, and fixtures (`environment/`, `solution/trajectories/`, `solution/rsi_loop/`) must use explicit placeholders (`YOUR_WORKSPACE_ID`, `YOUR_PROJECT_ID`, `https://platform.example.com/api`) and synthetic or strictly redacted data.
- **Keep live outputs out of git**: Direct all live run outputs, downloaded checkpoints, and raw receipts to `/tmp` or git-ignored `outputs/`. Curated summaries added under `solution/rsi_loop/` or `solution/trajectories/` must be manually scrubbed of IDs, tokens, signed URLs, and private data first.
- **Mandatory pre-commit secret audit**: Before every `git commit` or `git push`, inspect `git status` and `git diff --cached` for leaked secrets. If any secret is accidentally staged, unstage and scrub it before committing; if a secret is ever pushed to a public remote, **STOP immediately** and notify the user to revoke/rotate the credential (never treat force-push as sufficient).

## 1. Choose the Right Workflow

| Goal | Workflow |
| --- | --- |
| **Run / reproduce a task without Docker/Harbor** | `rsi-cookbook list` -> `rsi-cookbook stage <slug> --dest <dir>` -> run against `RSI_ENV_DIR` / `RSI_OUTPUT_DIR` -> `rsi-cookbook verify <slug> --stage-dir <dir>` |
| **Blind agent evaluation (no solution leak)** | `rsi-cookbook stage <slug> --dest <dir> --blind` (withholds `README.md`, `solution/`, `tests/`) -> run candidate agent -> `rsi-cookbook verify` |
| **Run live EnvLoop Jobs from `rsi-agent`** | Confirm explicit user authorization & `[rsi_loop.budget].max_cost_usd`, reuse pre-injected `ENVLOOP_*` via `--env active` (or unscoped fallback), verify cleanup |
| **Iterate inside an RSI Loop** | Import task inputs into `anchors/`, start `/rsi-new` with `[rsi_loop]` compute/budget metadata, record stages (`job_ids`, `asset_refs`) and deliver `report.html` / `workflow.json` |
| **Add or update a Harbor RSI task** | Follow [task-scaffold.md](references/task-scaffold.md), keep `tests/test.sh` relative, update `dataset.toml` + `README.md`, run full verification checklist |

## 2. Workspace Setup (Especially Inside `rsi-agent`)

`rsi-agent` runs as non-root user `agent` with a read-only `/envloop/runtime/el` CLI environment. Never write to `/workspace`, `/output`, `/logs/verifier`, `/opt`, or system Python.

Create a writable `.venv` inside the repository or workspace:

```bash
# Full install (includes envloop-cli[asset] >= 2.43.0)
uv venv --no-python-downloads --python "$(command -v python3)" .venv
uv pip install --python .venv/bin/python -e .

# Lightweight stdlib-only install (sufficient for `rsi-cookbook list|stage|verify` and offline `--plan`)
uv pip install --no-deps --python .venv/bin/python -e .
```

Use `.venv/bin/rsi-cookbook` (or `python3 -m rsi_cookbook`) directly without modifying global site-packages.

## 3. Running & Verifying Tasks Without Harbor

```bash
# 1. Inspect available tasks, job types, GPU requirements, and default budgets
.venv/bin/rsi-cookbook list
.venv/bin/rsi-cookbook list --json

# 2. Stage a task into a writable directory (never inside tasks/<slug>/)
.venv/bin/rsi-cookbook stage bench-codex-rollout-harbor --dest /tmp/work-codex
# For blind evaluation (omits README.md and solution/):
# .venv/bin/rsi-cookbook stage bench-codex-rollout-harbor --dest /tmp/work-codex --blind

# 3. Execute the oracle reference or your workflow using the staged env vars
RSI_ENV_DIR=/tmp/work-codex/environment \
RSI_OUTPUT_DIR=/tmp/work-codex/output \
  bash /tmp/work-codex/solution/solve.sh

# 4. Run the task's Harbor verifier (tests/test.sh) locally without Docker
.venv/bin/rsi-cookbook verify bench-codex-rollout-harbor --stage-dir /tmp/work-codex
```

`stage` writes `stage.json` at the root of `--dest` (never inside `output/`) with exact `RSI_ENV_DIR`, `RSI_OUTPUT_DIR`, `RSI_VERIFIER_LOG_DIR`, and `[rsi_loop]` budget metadata. `verify` exits `0` when `reward > 0` and `1` otherwise.

## 4. EnvLoop Credentials, Budget & Live Execution Rules

- **Credentials**: Live scripts accept both scoped `ENVLOOP_<ENV>_*` (`LOCAL` / `STAGING` / `PROD`) and generic `ENVLOOP_BASE_URL` / `ENVLOOP_API_KEY` / `ENVLOOP_WORKSPACE_ID` / `ENVLOOP_PROJECT_ID` (the layout pre-injected by `rsi-agent`).
  - Pass `--env active` (or omit `ENVLOOP_<ENV>_*`) to reuse generic `ENVLOOP_*` directly.
  - Never set only a subset of `ENVLOOP_<ENV>_*`: `resolve_envloop_env` refuses partial scoped credentials to prevent cross-environment mix-ups.
  - Never print, echo, log, or write `ENVLOOP_API_KEY` or other secrets into deliverables, `report.json`, or git-tracked files.
- **Authorization & budget**:
  - Paid/GPU Jobs, model downloads, and live platform submissions require explicit per-task authorization.
  - Always pass a finite positive `--max-cost-usd` aligned with `[rsi_loop.budget].max_cost_usd` in `task.toml`.
  - Confirm terminal status and GPU/service release (`cleanup_confirmed = true`, active/ready replicas `= 0`) before reporting completion.
  - When operating inside an active `rsi-agent` Loop (`rsi_status`), plan an iteration (`plan_iteration`) before submitting paid Jobs and record all real `job_ids` and pinned `asset_refs`.

## 5. Developing & Authoring Tasks Efficiently

Use [references/task-scaffold.md](references/task-scaffold.md) for copy-ready templates and adhere to these invariants:

1. **Isolated worktree**: Perform edits and verification in `.worktree/RSI-Cookbook-<task>/` on a dedicated branch; never edit `main` directly or commit transient `outputs/`.
2. **Task slug & naming**: `tasks/<type>-<model>-[purpose]-<method>-<engine>/` matching `[task].name = "envloop/<slug>"` in `task.toml`.
3. **Dual Harbor + non-Harbor compatibility**:
   - `environment/Dockerfile`: digest-pinned `python:3.12-slim`, only copies `environment/` templates/fixtures (never `solution/` or `tests/`).
   - `solution/solve.sh`: resolve `ENV_DIR` in priority order `RSI_ENV_DIR` -> `/workspace/environment` -> `$TASK_DIR/environment`; write deliverables to `${RSI_OUTPUT_DIR:-/output}`.
   - `tests/test.sh`: locate `verify.py` via `SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"` (never hardcode `/tests/verify.py`), passing `--output-dir "${RSI_OUTPUT_DIR:-/output}"` and `--verifier-log-dir "${RSI_VERIFIER_LOG_DIR:-/logs/verifier}"`.
   - `tests/verify.py`: pure stdlib, never imports candidate `/workspace` code in-process, writes atomic `reward.json` and `reward-report.json`.
4. **Offline-first & lazy optional imports**:
   - Keep offline `--plan`, `solve.sh` prepared mode, `verify.py`, and `rsi-cookbook list|stage|verify` runnable with bare Python 3.12 stdlib.
   - Lazy-import optional heavy/external dependencies (such as `PIL.Image` or `envhub.trajectory.evidence`) inside the functions that need them.
5. **Keep indexes synced**: Whenever adding, renaming, or removing tasks or `rsi_cookbook/` modules, update `dataset.toml`, root `README.md`, `AGENTS.md`, and affected task `README.md` command paths in the same change.
6. **Sanitized curated records**: Place reference trajectories under `tasks/<slug>/solution/trajectories/` (never `tasks/<slug>/trajectory.json`) and curated RSI-Loop summaries under `tasks/<slug>/solution/rsi_loop/`.

## 6. Pre-PR Verification Checklist

Run all checks in the task worktree before committing or updating a PR:

```bash
# 1. Strict typing (zero errors, zero warnings)
pyrefly check --min-severity=warn

# 2. Unit tests (including non-Harbor stage -> solve.sh -> verify loop for all tasks)
PYTHONPATH=. pytest -v tests/unit/

# 3. Bytecode compilation & offline --plan checks
python3 -m py_compile rsi_cookbook/*.py tutorials/*.py tasks/*/solution/*.py tasks/*/tests/*.py
python3 tasks/train-qwen35-0-8b-lora-sft-swift/solution/run.py --plan
python3 tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/run.py --plan

# 4. Open-source secret & hygiene audit (mandatory before commit/push)
git status --short
git diff --cached | grep -Eni '(AKIA[0-9A-Z]{16}|sk-(ant-|proj-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|X-Amz-Signature=|Bearer\s+[A-Za-z0-9._-]{16,}|(API_KEY|SECRET_ACCESS_KEY|ACCESS_KEY_ID|PASSWORD|TOKEN)\s*[:=]\s*["'\'']?[A-Za-z0-9_/+=-]{16,})' && echo "FAIL: potential secret in staged diff" && exit 1 || echo "OK: no obvious secrets in staged diff"

# 5. Whitespace & clean git status
git diff --check
```

Also verify Harbor `TaskConfig` validation for all `tasks/*/task.toml`, EnvHub `dataset.toml` declaration validation, and relative Markdown link resolution whenever touching tasks or documentation. Report actual verified vs unexecuted (e.g., live GPU) checks honestly in the PR description.
