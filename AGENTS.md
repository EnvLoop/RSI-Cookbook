# Collaboration Rules

This repository (**RSI-Cookbook**) maintains Harbor-formatted RSI tasks, reusable Python workflow helpers (`rsi_cookbook`), and introductory tutorials built on the public `envloop` Python SDK and `el` CLI. Getting started and task listings live in [README.md](README.md); cross-repository engineering rules follow [EliAgent AGENTS](https://github.com/EnvLoop/EliAgent/blob/main/AGENTS.md), and official Recipe and engine conventions follow [envloop-recipe](https://github.com/EnvLoop/envloop-recipe). Keep long-standing repository rules here and leave task-specific parameters in each task directory.

## Getting Started on a Task

1. Verify the repository, checkout path, current branch, and `git worktree list` before editing. Perform all modifications, generation, and verification in an isolated task worktree and branch (under `.worktree/RSI-Cookbook-<task>/` when inside an EliAgent workspace), leaving other checkouts untouched.
2. Interact with EnvLoop exclusively through the public `envloop` Python SDK and `el` CLI using placeholders and synthetic fixtures; never commit credentials, presigned URLs, internal deployment endpoints, real customer data, or unredacted private run receipts.

## Directory and Harbor Naming Conventions

1. Repository responsibilities are split across three top-level directories plus root [`dataset.toml`](dataset.toml):
   - `tasks/`: End-to-end RSI tasks in standard Harbor Task format, indexed by [`dataset.toml`](dataset.toml) (`schema = "envloop.dataset/v1"`, `type = "environment"`, `format = "harbor"`, `splits.test.path = "tasks"`).
   - `rsi_cookbook/`: Shared generic Python library modules (`cli.py`, `datasets.py`, `qwen_tool_chat.py`, `runner.py`, `trajectories.py`, `verifier.py`) reused across workflows and exposing the local `rsi-cookbook` CLI (`list`, `stage`, `verify`). Python packages and modules under `rsi_cookbook/` and `tutorials/` must use lowercase letters, digits, and underscores only (`str.isidentifier()`).
   - `tutorials/`: Introductory Python SDK and CLI quickstarts.
   - `.agents/skills/rsi-cookbook/` (symlinked at `.claude/skills/rsi-cookbook`): Project skill for `rsi-agent` and coding agents covering local non-Harbor task execution, `ENVLOOP_*` fallback rules, and Harbor RSI task scaffolding.
2. Each Harbor task directory under `tasks/` uses lowercase ASCII hyphen `kebab-case` (`tasks/<type>-<model>-[purpose]-<method>-<engine>/`), matching `[task].name = "envloop/<slug>"` in `task.toml` and aligning semantically with the [envloop-recipe Recipe naming convention](https://github.com/EnvLoop/envloop-recipe#recipe-命名):
   - `<type>` matches the primary EnvLoop Job type (`train`, `inference`, `bench`, or `sandbox`); combined training-and-inference tasks use `train` as the primary prefix and list engines in execution order (such as `swift-vllm`).
   - `<model>` records the model family and scale for fixed-backbone tasks (such as `qwen35-0-8b`, `qwen38-27b`, or `qwen4-35b-a3b`), or names the solver/task when backbone-agnostic (such as `codex` or `sft-data-process`).
   - `[purpose]` adds a concise domain or benchmark qualifier (such as `caxworld`) only when needed to distinguish tasks sharing the same model and method.
3. Every task under `tasks/<slug>/` must maintain a self-contained Harbor layout:
   - `task.toml` (`schema_version = "1.4"`): Declares `[task]`, `[metadata]` (`difficulty = "easy" | "medium" | "hard"`, `taxonomy`, `rsi_domain`), `[environment]` (lightweight container runtime for the orchestrating agent), `[agent]`, `[verifier]` (`environment_mode = "separate"`), `artifacts`, and `[rsi_loop]` (downstream EnvLoop Runner/Recipes, GPU/CPU compute requirements, spec templates, and `max_cost_usd` budget).
   - `instruction.md`: Clear task objective, environment input paths, and `/output` deliverable contract.
   - `environment/`: Digest-pinned `Dockerfile`, `.dockerignore`, EnvLoop JobSpec / Profile / asset config templates, and frozen input fixtures. Never copy `solution/` or `tests/` into the agent image.
   - `solution/`: Executable reference Oracle solution (`solve.sh` and reference scripts), sanitized reference rollout trajectories (`solution/trajectories/`), and RSI-Loop iteration history (`solution/rsi_loop/reports/` and `solution/rsi_loop/results/`). Never place post-run trajectories at `tasks/<slug>/trajectory.json`, which Harbor reserves for pre-seeded agent context.
   - `tests/`: Isolated separate-verifier `Dockerfile` (`COPY . /tests/`), `test.sh`, and `verify.py` writing atomic JSON to `/logs/verifier/reward.json` and `/logs/verifier/reward-report.json` without importing candidate `/workspace` code in-process.
4. Published platform ANS references inside scripts, TOML files, and documentation (such as `envloop/bash`, `envloop/harbor`, `envloop/sft-data-process`, `envloop/train-sft`, `envloop/train-qwen4-35b-a3b-lora-sft-swift`, or `envloop/inference-qwen4-35b-a3b-vllm`) must retain their exact published URIs and digests.
5. When adding, renaming, or removing any task, tutorial, or shared module, update [`dataset.toml`](dataset.toml), the concise English root [README.md](README.md) index, and repository-relative paths inside scripts (`git show <commit>:<path>`) in the same change. Do not add per-task `tasks/<slug>/README.md` files (keep problem specs in `instruction.md` and reference solutions/reports strictly under `solution/` to prevent blind-evaluation leakage).

## Development and Verification

1. Write transient runtime outputs only to ignored `outputs/` directories or temporary paths, never into tracked task directories (curated, sanitized RSI reports and reference summaries belong under `tasks/<slug>/solution/rsi_loop/` or `tasks/<slug>/solution/trajectories/`).
2. Keep Python dependencies in [pyproject.toml](pyproject.toml) aligned with the latest verified stable `envloop-cli` release without performing unrequested bulk upgrades, and ensure `pyrefly check --min-severity=warn` passes with zero errors and zero warnings across `rsi_cookbook` and `tutorials`.
3. Before committing, verify Harbor task compliance (`dataset.toml` and `tasks/*` pass Harbor `TaskConfig` validation and EnvLoop dataset preflight checks), all relative Markdown links resolve, all Python scripts compile and pass offline `--plan` checks, every task's `solution/solve.sh` → `tests/test.sh` oracle-verifier loop produces `reward = 1`, and `git diff --check` reports no whitespace errors.
4. GPU allocation, model downloads, live Job submissions, and billable execution require explicit per-task authorization; passing offline script, preflight, or documentation checks does not substitute for live platform verification.
5. After reviewing the diff, commit, push the task branch, and open or update a pull request (without AI attribution trailers or history rewrites), recording actual changes, verification evidence, and unexecuted checks accurately.
