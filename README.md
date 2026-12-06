# EnvLoop Cookbook

Practical examples for preparing data and building model workflows with EnvLoop.
This is a user repository: fork it, edit a Recipe, commit your changes, and upload
that commit to your own EnvLoop project.

## Getting started

Use Python 3.12+ and `envloop-cli[asset]`. Configure your project credentials in
the environment, then follow an example with a local agent such as Codex or with
your project's platform rsi-agent. Both use the same public `el` CLI.

## Examples

- [Qwen4-35B-A3B multimodal training and inference](examples/qwen4-35b-a3b-train-infer/README.md)
  publishes synthetic image-text data, runs Swift LoRA SFT, downloads its
  Checkpoint, and serves the base model with vLLM. Both Jobs inherit the Bash
  Runner's unified training/inference image.
- [Harbor Codex rollout](examples/harbor-codex-rollout/README.md) publishes an
  external-model Profile, enables EnvHub ProxyHub, submits a Bench Job, verifies
  evaluation Artifacts and automatic trajectories, and exports per-call records.
- [Finance decision preparation](examples/finance-decision-prepare/README.md):
  upload a Recipe, run a CPU Sandbox Job, and download a ready training Dataset
  with held-out validation, test, and calibration data.
- [SFT data processing](examples/sft-data-process/README.md) shows how to filter
  synthetic JSONL, run a CPU Sandbox Job, and verify the published Dataset.
- [PCB-Bench image-text SFT](examples/pcb-vlm-sft/README.md):
  publish a multimodal training Dataset, run Qwen3.8-27B LoRA SFT, verify the
  worker Checkpoint, and compare base and adapter inference on staging or local.
- [Swift text LoRA SFT](examples/swift-sft/README.md) publishes a synthetic Dataset,
  runs Qwen3.5-0.8B on one GPU through unified SFT with the Swift trainer, and
  verifies the adapter and GPU release.
- [MMDU-45k multi-image SFT](examples/mmdu45k-vlm-sft/README.md) uses
  Qwen3.8-27B and compares Base and LoRA on the same held-out long dialogues.
- [CaxWorld Swift LoRA](examples/caxworld-swift-lora/README.md) trains Qwen3.8-27B
  on desktop actions and compares next-action accuracy on held-out tasks.
- [Xuanji data Swift LoRA](examples/xuanji-data/README.md) runs five epochs on
  long text tool trajectories and measures the completion-only training loss.

Recipe source lives in [`envloop_cookbook/recipes/`](envloop_cookbook/recipes/).
