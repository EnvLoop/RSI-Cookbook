<h1 align="center">RSI-Cookbook</h1>

<p align="center">
  <strong>Open-Source Harbor v1.4 Recursive Self-Improvement Tasks, Utilities, and Agent Skills for <a href="https://envloop.ai">EnvLoop</a></strong>
</p>

<div align="center">

[![Website](https://img.shields.io/badge/website-envloop.ai-0ea5e9.svg)](https://envloop.ai)
[![Email](https://img.shields.io/badge/email-hello%40envloop.ai-6366f1.svg)](mailto:hello@envloop.ai)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](pyproject.toml)
[![Harbor](https://img.shields.io/badge/Harbor-v1.4-2ea44f.svg)](dataset.toml)

</div>

We provide two complementary layers for building and evaluating Recursive Self-Improvement (RSI) workflows across models, data, and agents: **`envloop`** and **`rsi-cookbook`**.

- **[`envloop`](https://envloop.ai)** (`envloop-cli` and Python SDK) is the managed execution platform for running `train`, `inference`, `bench`, and `sandbox` Jobs with pinned Assets, explicit budget caps, and verified resource cleanup.
- **`rsi-cookbook`** (this repository) provides self-contained Harbor v1.4 RSI tasks, reusable workflow utilities (`rsi_cookbook`), a lightweight local runner (`rsi-cookbook`), and built-in agent skills.

## Installation

1. Visit **[envloop.ai](https://envloop.ai)** to get access to EnvLoop, then authenticate via `el auth login` (or export `ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, and `ENVLOOP_PROJECT_ID`).
2. Clone this repository and install `rsi-cookbook` (includes `envloop-cli[asset]`):
   ```bash
   git clone https://github.com/EnvLoop/RSI-Cookbook.git
   cd RSI-Cookbook
   uv sync  # or: uv pip install --no-deps -e . for stdlib-only local staging & verification
   ```

## EnvLoop Primitives

Every task in this cookbook runs through the public [`envloop`](https://envloop.ai) Python SDK (`Client.remote`) and `el` CLI with pinned Runners, Recipes, and Datasets:

```python
from envloop import Client

with Client.remote() as client:
    receipt = client.jobs.submit_spec(request)
    job_id = receipt["job_id"]
    final_job = client.jobs.wait(job_id, timeout=300, cleanup=True)
    logs = client.jobs.logs(job_id, source="runtime")
    result = client.jobs.result(job_id)
```

### Tutorials

New to EnvLoop? Start with our introductory Python SDK tutorials:

- **Sandbox Hello World** ([`tutorials/hello_envloop.py`](tutorials/hello_envloop.py)) — publishes a minimal v3 Sandbox Recipe, submits a canonical `envloop.job/v2` Job, verifies resource cleanup, and streams runtime output:
  ```bash
  uv run python tutorials/hello_envloop.py --plan   # offline request preview (no API call)
  uv run python tutorials/hello_envloop.py          # run live Sandbox Job
  ```
- **Tinker-Compatible SFT Quickstart** ([`tutorials/tinker_sft_quickstart.py`](tutorials/tinker_sft_quickstart.py) · [Jupyter notebook](tutorials/tinker_sft_quickstart.ipynb)) — demonstrates EnvLoop's Tinker-compatible Pig Latin LoRA SFT workflow (`forward_backward`, `optim_step`, `save_weights_for_sampler`, `sample`) through `client.tinker.service_client(...)` on `envloop_tinker` (self-hosted) or `native_tinker` (external Tinker-compatible passthrough); live runs require `envloop-cli[train]` and interactive notebooks use the optional `[notebook]` extra:
  ```bash
  uv run python tutorials/tinker_sft_quickstart.py --plan                 # offline preview
  python tutorials/tinker_sft_quickstart.py --backend envloop_tinker      # self-hosted Tinker-compatible backend
  python tutorials/tinker_sft_quickstart.py --backend native_tinker       # external Tinker-compatible passthrough
  uv sync --extra notebook && uv run --extra notebook jupyter lab tutorials/tinker_sft_quickstart.ipynb
  ```

See the [tutorials README](tutorials/README.md) for credential setup and walkthroughs.

## RSI Tasks

Each task under [`tasks/`](tasks/) follows the Harbor v1.4 layout (`task.toml`, `instruction.md`, `environment/`, and isolated `tests/`) and is indexed by [`dataset.toml`](dataset.toml) (`envloop.dataset/v1`).

> **Blind-evaluation hygiene**: To prevent solution leakage, tasks do **not** ship per-task `README.md` files. Problem definitions live in `instruction.md`; where reference implementations and loop reports exist, they live strictly inside `solution/` and are withheld by `--blind`.

Tasks span four RSI domains:
- **Inference serving optimization**: long-context (128K), explicit thinking, strict cold-prefix anti-cache vLLM serving optimization on fixed `H100` (80 GB) envelopes under throughput, latency SLO, stability, quality, and budget gates.
- **Post-training & multimodal SFT**: Swift LoRA SFT on text and multimodal vision-language datasets with Checkpoint download and vLLM evaluation.
- **Agent benchmarking & rollouts**: external-model Harbor Bench Profiles, ProxyHub trajectory capture, and `envloop.dataset/v1` Record export.
- **Data curation & sandboxes**: SFT JSONL filtering, normalization, and optional LLM Judge evaluation.

| Task | Job Types | Compute | Scope | Links |
| :--- | :--- | :--- | :--- | :--- |
| `inference-qwen4-35b-a3b-128k-thinking-500tps-vllm` | `inference`, `bench` | up to 2×H100 | 128K cold-prefix thinking vLLM serving optimization toward Roofline-90 (`>= 178.39` TPS/$/hr, `>= 2779.25` C16 TPS, TTFT `<= 4.20s`, C1 `>= 1044.32` TPS, stability, `$35` budget) | [instruction](tasks/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm/task.toml) |
| `inference-qwen38-27b-128k-thinking-500tps-vllm` | `inference`, `bench` | up to 2×H100 | 128K cold-prefix thinking vLLM serving optimization (`>= 32` TPS/$/hr, 4K fixed `perf` decode `>= 500` TPS, prefill `>= 16K` TPS, TTFT `<= 100s`, `$75` budget) | [instruction](tasks/inference-qwen38-27b-128k-thinking-500tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen38-27b-128k-thinking-500tps-vllm/task.toml) |
| `inference-qwen38-27b-no-thinking-500tps-vllm` | `inference`, `bench` | 1×H100 | Single-GPU no-thinking vLLM serving optimization (`>= 500` C16 TPS, zero quality regression) | [instruction](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/task.toml) |
| `train-qwen4-35b-a3b-lora-sft-swift-vllm` | `train`, `inference` | configurable | External Dataset and parameter configuration, Swift LoRA SFT with public Job loss verification, and vLLM serving from the last training Checkpoint; offline preparation receives no success reward | [instruction](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/instruction.md) · [`task.toml`](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/task.toml) · [workflow reference](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/solution/README.md) |
| `train-qwen38-27b-caxworld-lora-sft-swift-vllm` | `train`, `inference` | 8×H200 / H100 | Desktop-action multimodal Swift LoRA SFT and paired Base vs LoRA vLLM evaluation | [instruction](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/instruction.md) · [`task.toml`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/task.toml) |
| `train-qwen38-27b-tb21-full-sft-swift-vllm` | `sandbox`, `train`, `inference`, `bench` | 8×H200 / 2×H200 | Open-source trajectory curation (TB 2.1 dedup), 8×H200 FSDP2 full-parameter SFT, and sequential vLLM + Harbor TB 2.1 evaluation (`$3300` budget) | [instruction](tasks/train-qwen38-27b-tb21-full-sft-swift-vllm/instruction.md) · [`task.toml`](tasks/train-qwen38-27b-tb21-full-sft-swift-vllm/task.toml) |
| `train-qwen35-0-8b-lora-sft-swift` | `train` | 1×H100 / H200 | Unified Swift text LoRA SFT with per-step loss and GPU cleanup verification | [instruction](tasks/train-qwen35-0-8b-lora-sft-swift/instruction.md) · [`task.toml`](tasks/train-qwen35-0-8b-lora-sft-swift/task.toml) |
| `bench-codex-rollout-harbor` | `bench` | CPU | External-model Codex Bench Profile, ProxyHub trajectory capture, and Record export | [instruction](tasks/bench-codex-rollout-harbor/instruction.md) · [`task.toml`](tasks/bench-codex-rollout-harbor/task.toml) |
| `sandbox-sft-data-process` | `sandbox`, `inference` | CPU / 1×H100 | SFT JSONL filtering/normalization with optional LLM Judge evaluation | [instruction](tasks/sandbox-sft-data-process/instruction.md) · [`task.toml`](tasks/sandbox-sft-data-process/task.toml) |

### Running & Verifying Locally

Tasks run natively via Harbor or without Docker using the built-in `rsi-cookbook` CLI:

```bash
# List all tasks, job types, compute envelopes, and budgets
rsi-cookbook list

# Stage a task for blind agent evaluation (withholds solution/ and tests/)
rsi-cookbook stage inference-qwen4-35b-a3b-128k-thinking-500tps-vllm --dest /tmp/work --blind

# Run an oracle reference (non-blind) and verify deliverables locally
rsi-cookbook stage inference-qwen38-27b-128k-thinking-500tps-vllm --dest /tmp/work-oracle
RSI_ENV_DIR=/tmp/work-oracle/environment RSI_OUTPUT_DIR=/tmp/work-oracle/output \
  bash /tmp/work-oracle/solution/solve.sh
rsi-cookbook verify inference-qwen38-27b-128k-thinking-500tps-vllm --stage-dir /tmp/work-oracle
```

## Utilities

The [`rsi_cookbook/`](rsi_cookbook/) package provides shared building blocks reused across tasks and local evaluation loops:

- [`runner.py`](rsi_cookbook/runner.py) — local non-Harbor `rsi-cookbook` CLI (`list`, `stage`, `verify`) and task discovery
- [`cli.py`](rsi_cookbook/cli.py) — `ElRunner` CLI wrapper, atomic `ENVLOOP_*` credential resolution, and JSON helpers. Job polling retries network failures, query timeouts, and HTTP 429/500/502/503/504 up to four attempts within the polling deadline; permission failures and unclassified errors fail immediately. Submission is never automatically retried.

The Qwen4 train-and-serve Task records a failed CLI command's error code, HTTP status, and redacted stderr in a private `live/cli-error.json` artifact before confirming resource cleanup.
- [`datasets.py`](rsi_cookbook/datasets.py) — `envloop.dataset/v1` builders, synthetic multimodal fixtures, and SHA/pin validators
- [`qwen_tool_chat.py`](rsi_cookbook/qwen_tool_chat.py) — Qwen chat/tool rendering and completion payload helpers
- [`trajectories.py`](rsi_cookbook/trajectories.py) — ProxyHub trajectory conversion and Record Dataset export
- [`verifier.py`](rsi_cookbook/verifier.py) — atomic verifier output writers (`reward.json`, `reward-report.json`)

## Agent Skills

RSI-Cookbook ships with a built-in project skill at [`.agents/skills/rsi-cookbook/SKILL.md`](.agents/skills/rsi-cookbook/SKILL.md) (symlinked at `.claude/skills/rsi-cookbook`) for `rsi-agent`, Claude Code, and other coding agents. It covers:

- Non-Harbor staging (`--blind` vs cookbook mode) and local verification inside `rsi-agent` workspaces
- Atomic `ENVLOOP_*` credential fallback (`local` / `staging` / `prod` / `active`) and budget guardrails
- Harbor v1.4 RSI task scaffolding ([`task-scaffold.md`](.agents/skills/rsi-cookbook/references/task-scaffold.md))
- Open-source information security and secret hygiene rules

## Development & Verification

```bash
pyrefly check --min-severity=warn
PYTHONPATH=. pytest -v tests/unit/
git diff --check
```

See [AGENTS.md](AGENTS.md) for repository layout, Harbor naming conventions, and contribution guidelines.

## Contributing & Contact

This project is built in the spirit of open science and reproducible recursive self-improvement. Issues, new tasks, and pull requests are welcome.

- **Website**: [https://envloop.ai](https://envloop.ai)
- **Email**: [hello@envloop.ai](mailto:hello@envloop.ai)

## Citation & License

Licensed under [Apache License 2.0](LICENSE). If you use RSI-Cookbook in your research or engineering, please cite:

```text
EnvLoop Team, 2026. RSI-Cookbook: Open-Source Harbor RSI Tasks and Workflows for EnvLoop. https://envloop.ai
```

```bibtex
@misc{envloop2026rsicookbook,
  title        = {RSI-Cookbook: Open-Source Harbor RSI Tasks and Workflows for EnvLoop},
  author       = {EnvLoop Team},
  year         = {2026},
  url          = {https://envloop.ai},
  howpublished = {\url{https://github.com/EnvLoop/RSI-Cookbook}},
  note         = {Version 0.3.0}
}
```
