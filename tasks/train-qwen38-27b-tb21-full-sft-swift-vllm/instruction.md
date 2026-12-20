# Qwen3.8-27B Full-Parameter SFT on Open-Source Trajectories & Terminal-Bench 2.1 Evaluation

## Objective

Configure, validate, and optionally execute an end-to-end RSI-Agent workflow for `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) combining:

1. **Contamination-audited data curation (`sandbox`)**: Build versioned `envloop.dataset/v1` SFT datasets from clean open-source terminal/SWE trajectories via `envloop/sandbox-tb21-sft-data-prepare`, rejecting Terminal-Bench 1.0/2.0 sources and deduplicating against all 89 `envloop/terminal-bench-2-1@1.1.1` tasks (`dedup_ngram >= 13`, `leaked_published_rows = 0`).
2. **Single-node 8×H200 full-parameter SFT (`train`)**: Train `Qwen/Qwen3.8-27B` using `envloop/train-qwen38-27b-full-sft-swift` with BF16 FSDP2, `lora_rank = 0`, `loss_scope = "all_assistant"`, `packing = true`, `use_liger_kernel = true`, `freeze_vit = true`, global batch size 32 (`8 × 1 × 4`), 32K–64K context, and portable ~55 GB HF `safetensors` ANS Checkpoint publication.
3. **Sequential vLLM + Harbor Terminal-Bench 2.1 evaluation (`inference` + `bench`)**: Release all 8 training GPUs first (`cleanup_confirmed = true`), then launch `2 × H200` (or `4 × H100`) 64K FP8 vLLM serving `inputs.model = <ANS checkpoint>` and evaluate Base vs Candidate on `envloop/terminal-bench-2-1@1.1.1` (25-task Dev screen → 89-task full `k=3` / `k=5`).

## Milestones & Guardrails

- **M0 (Smoke + Baseline)**: 5-step 8×H200 full-SFT smoke + 55 GB ANS reload + freeze Base `B_0` on TB 2.1.
- **M1 (Phase A Data Screen)**: 4×H200 LoRA r=64 Dev pass rate `>= B_0(dev) + 4 pp` with no format regression.
- **M2 (Phase B Minimum Viable Win)**: 8×H200 full-SFT full 89-task `k=3` pass rate `>= B_0 + 5 pp` (paired bootstrap 95% CI lower bound > 0).
- **M3 (Stretch & Early-Stop-on-Success)**: Full 89-task `k=5` pass rate `>= B_0 + 8–10 pp`.
- **Hard Guardrails**: Never run Train and Inference concurrently under an 8-GPU project cap; verify `cleanup_confirmed = true` after every GPU Job; reject any dataset lacking a zero-leak `dedup-audit.json`.

## Inputs & Environment Specs

- `/workspace/environment/assets.toml`: Pinned Runner, Recipe names, `envloop-recipe` commit, and TB 2.1 benchmark dataset URI.
- `/workspace/environment/data-recipe.example.toml`: Round-1 `data_recipe` template adjustable across RSI iterations.

## Required Deliverables in `/output`

1. `/output/plan.json`: Validated workflow plan pinning `Qwen/Qwen3.8-27B`, `model_revision`, `assets`, sequential GPU lifecycle, `milestones` (`M0`–`M3`), and budget caps (`max_cost_usd`).
2. `/output/data-recipe.json`: Validated contamination-safe Round-1 `data_recipe` (`dedup_ngram >= 13`, zero blacklisted sources).
3. `/output/train-profile.json`: Resolved 8×H200 FSDP2 full-parameter SFT profile (`lora_rank = 0`, `loss_scope = "all_assistant"`, `packing = true`, `use_liger_kernel = true`, `freeze_vit = true`, `gpus * per_device_train_batch_size * gradient_accumulation_steps == 32`, `memory_mb >= 524288`, `storage_mb >= 524288`).
4. `/output/report.json`: Run status summary (`"prepared"`, `"trained"`, or `"passed"` with paired Base vs Candidate `scores` and zero `cleanup_errors`).
