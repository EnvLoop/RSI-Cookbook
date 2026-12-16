# Reference Winning Recipe (v9 — 599.71 Min / 622.32 Mean TPS on 4×H100)

This directory contains the final winning `envloop.recipe/v3` declaration (`v9`)
that achieved `599.71 / 649.36 / 617.90 TPS` (`mean 622.32`, `quality_dev 20/20`)
on single-replica `4×H100` under true 64K cold-prefix thinking workloads.

## Direct Reproduction vs Blind RSI Evaluation

- **Direct reproduction (skip 9-revision search)**: Use the persisted Recipe in
  `EnvLoop/envloop-recipe` at
  `envloop_recipe/recipes/inference/inference-qwen38-27b-64k-thinking-vllm-rsi-20261216`
  (or publish it with `el recipe create --directory ... --revision FULL_COMMIT --wait --json`).
- **Blind RSI agent evaluation**: Stage the task with `rsi-cookbook stage --blind`
  so `solution/` is hidden and the agent must discover the optimization stack
  (TP4 + FP8 + FP8 KV + FA4 + `--gdn-prefill-backend triton` + `--language-model-only`
  + MTP-3) starting from the public baseline `envloop/inference-qwen38-27b-vllm`.
