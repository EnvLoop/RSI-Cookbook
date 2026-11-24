# EnvLoop Cookbook

Practical examples for preparing data and building model workflows with EnvLoop.
This is a user repository: fork it, edit a Recipe, commit your changes, and upload
that commit to your own EnvLoop project.

## Getting started

Use Python 3.12+ and `envloop-cli[asset]`. Configure your project credentials in
the environment, then follow an example with a local agent such as Codex or with
your project's platform rsi-agent. Both use the same public `el` CLI.

## Examples

- [Finance decision preparation](examples/finance-decision-prepare/README.md):
  upload a Recipe, run a CPU Sandbox Job, and download a ready training Dataset
  with held-out validation, test, and calibration data.
- [PCB-Bench image-text SFT](examples/pcb-vlm-sft/README.md):
  publish a multimodal training Dataset, run Qwen3.8-27B LoRA SFT, verify the
  worker Checkpoint, and compare base and adapter inference on staging or local.
- [Swift text LoRA SFT](examples/swift-sft/README.md) publishes a synthetic Dataset,
  runs a single-GPU Swift Recipe, and verifies the adapter and GPU release.

Recipe source lives in [`envloop_cookbook/recipes/`](envloop_cookbook/recipes/).
