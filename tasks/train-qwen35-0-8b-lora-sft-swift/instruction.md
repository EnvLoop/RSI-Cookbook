# Swift Text LoRA SFT on Qwen3.5-0.8B

## Objective

Configure and validate a four-step `Qwen/Qwen3.5-0.8B` text LoRA SFT workflow using `envloop/train-sft` (`trainer = "swift"`) on `envloop/bash`, consuming the pinned asset template and synthetic OpenAI-format Dataset under `/workspace/environment/` (`assets.example.toml` and `records.jsonl`). When authorized with `--confirm-paid` and live project credentials, publish the Dataset, submit the single-GPU (`H100` or `H200`) Train Job, verify finite per-step optimizer loss and durable worker Checkpoint download, and confirm GPU release.

## Inputs & Environment Specs

- `/workspace/environment/assets.example.toml`: Template pinning `envloop/bash@<40-hex-commit>`, `envloop/train-sft@<64-hex-digest>`, the Hopper kernel unified image digest, and the `Qwen/Qwen3.5-0.8B` Hugging Face commit.
- `/workspace/environment/records.jsonl`: Four synthetic OpenAI conversation rows.

## Required Deliverables in `/output`

1. `/output/plan.json`: Validated workflow plan recording `recipe = "envloop/train-sft"`, `trainer = "swift"`, `model = "Qwen/Qwen3.5-0.8B"`, `steps = 4`, `records = 4`, and the exact fixture `sha256`.
2. `/output/report.json`: Execution report recording `status` (`"passed"` for verified live execution or `"prepared"` for offline validation); when live paid execution runs, `report.json` must also include `job_id`, `trial_id`, `checkpoint`, four finite per-step loss `observations`, and `cleanup_confirmed = true`.
