# EnvLoop Cookbook

Practical examples for preparing data and building model workflows with EnvLoop.
This is a user repository: fork it, edit a Recipe, commit your changes, and upload
that commit to your own EnvLoop project.

## Getting started

Use Python 3.12+ and install project dependencies (`envloop-cli[asset]>=2.43.0`) with `uv sync` or `python -m pip install -e .`.
Configure your project credentials in the environment (or `uv run el auth login`),
then start with the SDK tutorial or follow an end-to-end cookbook workflow using a local
agent such as Codex or your project's platform rsi-agent.

## Tutorials

- [Hello EnvLoop Sandbox (Python SDK)](tutorials/README.md) runs [`tutorials/hello_envloop.py`](tutorials/hello_envloop.py)
  through `envloop.Client.remote()` to execute a minimal `envloop/bash` Sandbox Hello World
  Recipe, verify resource cleanup, and echo the captured runtime output.

## Examples

- [Qwen4-35B-A3B multimodal training and inference](envloop_cookbook/train_qwen4_35b_a3b_lora_sft_swift_vllm/README.md)
  publishes synthetic image-text data, runs Swift LoRA SFT, downloads its
  Checkpoint, and serves the base model with vLLM. Both Jobs inherit the Bash
  Runner's unified training/inference image.
- [Harbor Codex rollout](envloop_cookbook/bench_codex_rollout_harbor/README.md) publishes an
  external-model Profile, enables EnvHub ProxyHub, submits a Bench Job, verifies
  evaluation Artifacts and automatic trajectories, and exports per-call records.
- [SFT data processing](envloop_cookbook/sandbox_sft_data_process/README.md) shows how to filter
  synthetic JSONL, run a CPU Sandbox Job, and verify the published Dataset.
- [Swift text LoRA SFT](envloop_cookbook/train_qwen35_0_8b_lora_sft_swift/README.md) publishes a synthetic Dataset,
  runs Qwen3.5-0.8B on one GPU through unified SFT with the Swift trainer, and
  verifies the adapter and GPU release.
- [CaxWorld Swift LoRA](envloop_cookbook/train_qwen38_27b_caxworld_lora_sft_swift_vllm/README.md) trains Qwen3.8-27B
  on desktop actions and compares next-action accuracy on held-out tasks.
