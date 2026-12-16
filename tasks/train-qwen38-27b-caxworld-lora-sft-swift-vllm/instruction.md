# CaxWorld Desktop-Action Multimodal LoRA SFT & Paired vLLM Evaluation

## Objective

Configure, validate, and optionally execute a multimodal `Qwen/Qwen3.8-27B` Swift LoRA SFT and paired Base-vs-LoRA `vLLM` desktop-action evaluation workflow on CaxWorld using the pinned EnvLoop Runner and Recipe manifest in `/workspace/environment/assets.toml`.

## Inputs & Environment Specs

- `/workspace/environment/assets.toml`: Immutable Runner (`envloop/bash@<40-hex>`) and Recipe digests (`envloop/train-sft@<64-hex>`, `envloop/qwen38-27b-vlm@<64-hex>`).
- Training profiles target single-node Hopper shapes (`h200-4`, `h200-8`, `h100-8`) with 32,768-token context, BF16 FSDP2, global batch size 32, and explicit budget caps (`max_cost_usd`).

## Required Deliverables in `/output`

1. `/output/plan.json`: Validated workflow configuration pinning `Qwen/Qwen3.8-27B`, `assets.toml` digests, `source_uri`, step count, and `max_cost_usd`.
2. `/output/train-profile.json`: Resolved FSDP2 single-node training profile settings (`train.resources.gpus * train.params.per_device_train_batch_size * train.params.gradient_accumulation_steps == 32`).
3. `/output/report.json`: Run status summary (`"prepared"`, `"trained"`, or `"passed"` with paired Base vs LoRA `scores` and zero `cleanup_errors`).
