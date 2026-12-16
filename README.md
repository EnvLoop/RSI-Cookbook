# EnvLoop Cookbook

Practical examples for preparing data and building model workflows with EnvLoop.
This is a user repository: fork it, edit a Recipe, commit your changes, and upload
that commit to your own EnvLoop project.

## Getting started

Use Python 3.12+ and `envloop-cli[asset]`. Configure your project credentials in
the environment, then follow an example with a local agent such as Codex or with
your project's platform rsi-agent. Both use the same public `el` CLI.

## Examples

- [Qwen4-35B-A3B multimodal training and inference](envloop_cookbook/qwen4_35b_a3b_train_infer/README.md)
  publishes synthetic image-text data, runs Swift LoRA SFT, downloads its
  Checkpoint, and serves the base model with vLLM. Both Jobs inherit the Bash
  Runner's unified training/inference image.
- [Harbor Codex rollout](envloop_cookbook/harbor_codex_rollout/README.md) publishes an
  external-model Profile, enables EnvHub ProxyHub, submits a Bench Job, verifies
  evaluation Artifacts and automatic trajectories, and exports per-call records.
- [SFT data processing](envloop_cookbook/sft_data_process/README.md) shows how to filter
  synthetic JSONL, run a CPU Sandbox Job, and verify the published Dataset.
- [Swift text LoRA SFT](envloop_cookbook/swift_sft/README.md) publishes a synthetic Dataset,
  runs Qwen3.5-0.8B on one GPU through unified SFT with the Swift trainer, and
  verifies the adapter and GPU release.
- [CaxWorld Swift LoRA](envloop_cookbook/caxworld_swift_lora/README.md) trains Qwen3.8-27B
  on desktop actions and compares next-action accuracy on held-out tasks.
- [Xuanji data Swift LoRA](envloop_cookbook/xuanji_data/README.md) runs five epochs on
  long text tool trajectories and measures the completion-only training loss.
