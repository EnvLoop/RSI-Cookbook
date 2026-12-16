# RSI Cookbook

Harbor-formatted Recursive Self-Improvement (RSI) tasks, reusable workflow utilities, and introductory Python SDK tutorials built on EnvLoop.

## Repository Layout

- [`dataset.toml`](dataset.toml): `envloop.dataset/v1` (`type = "environment"`, `format = "harbor"`) declaration indexing all RSI tasks under [`tasks/`](tasks).
- [`tasks/`](tasks): End-to-end RSI workflows packaged as standard Harbor Tasks (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`):
  - `environment/`: Container `Dockerfile`, EnvLoop compute/asset configuration templates, JobSpecs, and frozen synthetic fixtures.
  - `solution/`: Reference executable solution (`solve.sh` and workflow scripts), reference rollout trajectories (`solution/trajectories/`), and RSI-Loop iteration records (`solution/rsi_loop/{reports,results}/`).
  - `tests/`: Isolated Harbor verifier (`Dockerfile`, `test.sh`, `verify.py`) writing `/logs/verifier/reward.json` and `/logs/verifier/reward-report.json`.
- [`rsi_cookbook/`](rsi_cookbook): Shared Python library providing `el` CLI Job orchestration and GPU release confirmation (`rsi_cookbook.cli`), `envloop.dataset/v1` declaration and synthetic fixture builders (`rsi_cookbook.datasets`), Qwen multimodal tool-chat replay rendering (`rsi_cookbook.qwen_tool_chat`), ProxyHub trajectory-to-record conversion (`rsi_cookbook.trajectories`), and Harbor verifier output helpers (`rsi_cookbook.verifier`).
- [`tutorials/`](tutorials/README.md): Minimal quickstart tutorials using `envloop.Client.remote()`.

## Getting Started

Use Python 3.12+ and install project dependencies (`envloop-cli[asset]>=2.43.0`) together with the `rsi_cookbook` package via `uv sync` or `python -m pip install -e .`. Configure your project credentials in the environment (or `uv run el auth login`), then start with the SDK tutorial or inspect and run any Harbor task under `tasks/`.

## Tutorials

- [Hello EnvLoop Sandbox (Python SDK)](tutorials/README.md) runs [`tutorials/hello_envloop.py`](tutorials/hello_envloop.py) through `envloop.Client.remote()` to execute a minimal `envloop/bash` Sandbox Hello World Recipe, verify resource cleanup, and echo captured runtime output.

## Harbor RSI Tasks

- [Qwen4-35B-A3B multimodal training and inference](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/README.md) ([`task.toml`](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/task.toml)) prepares synthetic image-text data, runs Swift LoRA SFT, downloads its Checkpoint, and serves the base model with vLLM.
- [Harbor Codex rollout](tasks/bench-codex-rollout-harbor/README.md) ([`task.toml`](tasks/bench-codex-rollout-harbor/task.toml)) prepares an external-model Profile, enables EnvHub ProxyHub, submits a Bench Job, verifies evaluation Artifacts and automatic trajectories, and exports per-call records.
- [SFT data processing](tasks/sandbox-sft-data-process/README.md) ([`task.toml`](tasks/sandbox-sft-data-process/task.toml)) filters and normalizes synthetic conversation JSONL through `envloop/sft-data-process` and optional Qwen3.8-27B LLM Judge scoring.
- [Swift text LoRA SFT](tasks/train-qwen35-0-8b-lora-sft-swift/README.md) ([`task.toml`](tasks/train-qwen35-0-8b-lora-sft-swift/task.toml)) publishes a synthetic OpenAI Dataset, runs Qwen3.5-0.8B on one Hopper GPU with the Swift trainer, and verifies per-step loss, adapter download, and GPU release.
- [CaxWorld Swift LoRA](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/README.md) ([`task.toml`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/task.toml)) trains Qwen3.8-27B on desktop actions, tracks multi-GPU ablation reports under [`solution/rsi_loop/reports/performance.md`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/rsi_loop/reports/performance.md), and compares Base vs LoRA next-action accuracy via vLLM.
