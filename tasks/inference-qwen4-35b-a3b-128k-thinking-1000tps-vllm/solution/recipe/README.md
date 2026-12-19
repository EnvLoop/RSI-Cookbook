# Reference Recipe — Qwen4-35B-A3B 128K Thinking Cold-Prefix (v2)

This directory packages the `envloop.recipe/v3` declaration and engine change for the best verified
candidate for `envloop/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm`:

- **Pinned published recipe**:
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm-v2@2d5feac32f31583f296d0593713868b5e4614836a5e2c369a59ccf4cf8d12a5e`
- **Baseline recipe**:
  `envloop://recipes/envloop/inference-qwen4-35b-a3b-vllm@a40c67d0ef0339ba0226fa7ab10bf456b11b82cb57c9fa8b95050c6b4e2971c8`
- **Engine image override** (Job `params.image`):
  `ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c`
- **Model**: `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`
- **Verified serving topology**: single-replica 2×H100 (TP2, DP1), `max_model_len = 131072`,
  `enable_prefix_caching = false`, host `memory_mb = 196608`.

## What changed vs the baseline recipe

1. **`recipe.toml`** — same `envloop.recipe/v3` inference contract with:
   - candidate recipe name and source metadata (`https://github.com/envloop-cookbook/RSI-Cookbook`,
     paths `entrypoint.sh`, `envloop_recipe`);
   - 128K-compatible schema: `max_model_len` default/max `131072`, `max_num_batched_tokens` parameter
     (`4096..131072`, default `65536`), `data_parallel_size` parameter, and a locked `engine_args`
     default covering `enforce_eager=false`, `max_num_seqs=64`, `enable_prefix_caching=false`,
     `enable_chunked_prefill=true`, `async_scheduling=true`, `disable_log_requests=true`,
     `quantization="fp8"`, `kv_cache_dtype="fp8"`, `reasoning_parser="qwen4"`, `tokenizer_mode="qwen4"`,
     `trust_remote_code=true`, `seed=17`, `generation_config="vllm"`, `language_model_only=true`,
     `gdn_prefill_backend="triton"`, `max_num_batched_tokens=65536`,
     `speculative_config={method="mtp", num_speculative_tokens=3}`,
     `engram_config={cpu_offload=true}`.
2. **`envloop_recipe/engines/inference/serve.py`** (diagnostic fork; see `serve.py.patch`) —
   prints tracebacks on prefetch failure, skips the stat-only `safe_tree` call after HF materialization
   (weights are still checked for safe tensors + `config.json`), redirects engine stdout/stderr to
   `/tmp/envloop_vllm.log`, and falls back to a diagnostic HTTP server if the engine exits.
   `cli_args.py`, middleware, checkpoint adapter and all recipe engine semantics are unchanged from
   the baseline recipe tree.
3. **Engine image** — the published vLLM 0.36 Qwen4 image digest is selected via Job `params.image`
   (newer than the baseline vLLM image, needed for Qwen4 tokenizer/parser support).

The packaged `recipe.toml` is the exact immutable declaration of the published v2 recipe. To reproduce
the recipe source tree from the baseline recipe snapshot, apply `serve.py.patch` to
`envloop_recipe/engines/inference/serve.py` and keep the remaining `envloop_recipe/` files unchanged;
`entrypoint.sh` launches `/usr/bin/python3 -I .../serve.py`.

## Measured result

The frozen full evaluation (102 requests) measured `aggregate_output_tps_c16_min = 241.3511`
(`target >= 1000`), `ttft_p95_sec = 63.0419` (`target <= 20`),
`cold_start_ready_sec = 1421.7132` (`target <= 600`), `c16_stability_ratio = 0.9356`,
`c1_output_tps = 123.7579`, `quality_dev = 20/20`, and long-context exact answers `48/48`.
Hard gates were **not** cleared; see `../rsi_loop/reports/performance.md` for the full gate table,
caveats, budget/cleanup evidence, and why the gates failed.

## Sources

- Task contract: `tasks/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm/instruction.md`,
  `environment/protocol.json`, `tests/verify.py`.
- Model architecture: <https://huggingface.co/Qwen/Qwen4-35B-A3B>.
- Serving profile: Qwen4 paper <https://arxiv.org/abs/2612.17856> (single-H100 FP8 prefill ~32–36K tok/s,
  c=64 MTP decode ~4050 tok/s).
- Platform Recipe and inference Job docs: <https://docs.envloop.ai>.
