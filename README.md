# RSI Cookbook

Harbor-formatted Recursive Self-Improvement (RSI) tasks, reusable workflow utilities, and introductory Python SDK tutorials built on EnvLoop.

## Repository Layout

- [`dataset.toml`](dataset.toml): `envloop.dataset/v1` (`type = "environment"`, `format = "harbor"`) declaration indexing all RSI tasks under [`tasks/`](tasks).
- [`tasks/`](tasks): End-to-end RSI workflows packaged as standard Harbor Tasks (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`):
  - `environment/`: Container `Dockerfile`, EnvLoop compute/asset configuration templates, JobSpecs, and frozen synthetic fixtures.
  - `solution/`: Reference executable solution (`solve.sh` and workflow scripts), reference rollout trajectories (`solution/trajectories/`), and RSI-Loop iteration records (`solution/rsi_loop/{reports,results}/`).
  - `tests/`: Isolated Harbor verifier (`Dockerfile`, `test.sh`, `verify.py`) writing `/logs/verifier/reward.json` and `/logs/verifier/reward-report.json`.
- [`rsi_cookbook/`](rsi_cookbook): Shared Python library providing `el` CLI Job orchestration, `ENVLOOP_*` credential resolution, and GPU release confirmation (`rsi_cookbook.cli`), local non-Harbor task runner CLI (`rsi_cookbook.runner`), `envloop.dataset/v1` declaration and synthetic fixture builders (`rsi_cookbook.datasets`), Qwen multimodal tool-chat replay rendering (`rsi_cookbook.qwen_tool_chat`), ProxyHub trajectory-to-record conversion (`rsi_cookbook.trajectories`), and Harbor verifier output helpers (`rsi_cookbook.verifier`).
- [`tutorials/`](tutorials/README.md): Minimal quickstart tutorials using `envloop.Client.remote()`.
- [`.agents/skills/rsi-cookbook/`](.agents/skills/rsi-cookbook/SKILL.md) (linked from `.claude/skills/rsi-cookbook`): Project skill guiding `rsi-agent` (Claude Code, Codex, Antigravity CLI) through non-Harbor staging/verification, `ENVLOOP_*` credential hygiene, and Harbor RSI task authoring.

## Getting Started

Use Python 3.12+ and install project dependencies (`envloop-cli[asset]>=2.43.0`) together with the `rsi_cookbook` package via `uv sync` or `python -m pip install -e .`. Configure your project credentials in the environment (`ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, `ENVLOOP_PROJECT_ID`, or `uv run el auth login`), then start with the SDK tutorial or run any Harbor task locally without Docker/Harbor via the `rsi-cookbook` CLI:

```bash
# List tasks, compute shapes, and default budgets
rsi-cookbook list

# Stage a task into a writable local or rsi-agent workspace (add --blind to withhold README.md and solution/)
rsi-cookbook stage bench-codex-rollout-harbor --dest /tmp/work-codex

# Run the reference solution or your agent against RSI_ENV_DIR / RSI_OUTPUT_DIR, then verify without Harbor
rsi-cookbook verify bench-codex-rollout-harbor --stage-dir /tmp/work-codex
```

Live scripts that accept `--env` (`local` / `staging` / `prod`) also accept `--env active` and automatically fall back to generic `ENVLOOP_*` credentials when no `ENVLOOP_<ENV>_*` variables are set, allowing direct execution inside `rsi-agent` workspaces.

## Tutorials

- [Hello EnvLoop Sandbox (Python SDK)](tutorials/README.md) runs [`tutorials/hello_envloop.py`](tutorials/hello_envloop.py) through `envloop.Client.remote()` to execute a minimal `envloop/bash` Sandbox Hello World Recipe, verify resource cleanup, and echo captured runtime output.

## Harbor RSI Tasks

- [Qwen4-35B-A3B multimodal training and inference](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/README.md) ([`task.toml`](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/task.toml)) configures external datasets and Swift LoRA SFT / vLLM requests, with caller-defined evaluation and a synthetic offline Oracle.
- [Harbor Codex rollout](tasks/bench-codex-rollout-harbor/README.md) ([`task.toml`](tasks/bench-codex-rollout-harbor/task.toml)) prepares an external-model Profile, enables EnvHub ProxyHub, submits a Bench Job, verifies evaluation Artifacts and automatic trajectories, and exports per-call records.
- [SFT data processing](tasks/sandbox-sft-data-process/README.md) ([`task.toml`](tasks/sandbox-sft-data-process/task.toml)) filters and normalizes synthetic conversation JSONL through `envloop/sft-data-process` and optional Qwen3.8-27B LLM Judge scoring.
- [Swift text LoRA SFT](tasks/train-qwen35-0-8b-lora-sft-swift/README.md) ([`task.toml`](tasks/train-qwen35-0-8b-lora-sft-swift/task.toml)) publishes a synthetic OpenAI Dataset, runs Qwen3.5-0.8B on one Hopper GPU with the Swift trainer, and verifies per-step loss, adapter download, and GPU release.
- [CaxWorld Swift LoRA](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/README.md) ([`task.toml`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/task.toml)) trains Qwen3.8-27B on desktop actions, tracks multi-GPU ablation reports under [`solution/rsi_loop/reports/performance.md`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/rsi_loop/reports/performance.md), and compares Base vs LoRA next-action accuracy via vLLM.
- [Qwen3.8-27B no-thinking vLLM serving (>= 500 TPS, 1x H100)](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/README.md) ([`task.toml`](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/task.toml)) evolves `envloop/inference-qwen38-27b-vllm` (`enable_thinking = false`) from 18.00 TPS to **684.88 TPS** on 1x H100 with FP8 weights/KV, `--language-model-only`, and native MTP-1 ([`performance.md`](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md)).
- [Qwen3.8-27B 64K long-context + thinking + cold-prefix vLLM serving (>= 500 TPS, 4x H100)](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/README.md) ([`task.toml`](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/task.toml)) optimizes Qwen3.8-27B under 32K–60K cold-prefix prompts (`enable_prefix_caching = false`, unique CSPRNG nonces) and `enable_thinking = true` from 6.09 TPS to **599.71 min / 622.32 mean TPS** (20/20 quality) on single-replica 4x H100 via TP4, FP8/FA4, `--gdn-prefill-backend triton`, and native MTP-3 ([`performance.md`](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md)).
