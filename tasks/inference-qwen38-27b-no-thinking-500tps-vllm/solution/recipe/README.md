# Reference Winning Recipe (1×H100 — 684.88 TPS No-Thinking)

This directory contains the reference `envloop.recipe/v3` declaration matching
the winning Iter 5 (`opt4-mtp1`) 1×H100 configuration that achieved `684.88 TPS`
(`C1 85.94 tok/s`, `quality_dev 14/20`) on `Qwen/Qwen3.8-27B`:

- `quantization = "fp8"`, `kv_cache_dtype = "fp8"`, `language_model_only = true`
- `enforce_eager = false` (CUDA Graphs), `max_num_seqs = 64`, `max_num_batched_tokens = 16384`
- `speculative_config = { method = "mtp", num_speculative_tokens = 1 }`
- `prefetch_base_model = true` (HF Xet high-performance base weight prefetch)

## Direct Reproduction vs Blind RSI Evaluation

- **Direct reproduction**: Copy `recipe.toml` and `entrypoint.sh` into a clean
  `envloop-recipe` commit and publish with `el recipe create --directory ... --revision FULL_COMMIT --wait --json`.
- **Blind RSI agent evaluation**: Stage with `rsi-cookbook stage --blind` to hide
  `solution/` so the agent discovers the 1×H100 optimization stack starting from
  `envloop/inference-qwen38-27b-vllm`.
