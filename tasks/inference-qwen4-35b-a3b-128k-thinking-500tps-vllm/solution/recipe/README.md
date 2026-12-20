# Reference Recipe — Qwen4-35B-A3B 128K Thinking Cold-Prefix (500 TPS task, iter 1)

This directory packages the `envloop.recipe/v3` declaration and modified engine files for the
measured candidate for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`:

- **Pinned published recipe**:
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@207e2f83cbc6efbee59a731ae48b157926cd322e54e672c2c253d24b4b25958a`
- **Baseline recipe**:
  `envloop://recipes/envloop/inference-qwen4-35b-a3b-vllm@a40c67d0ef0339ba0226fa7ab10bf456b11b82cb57c9fa8b95050c6b4e2971c8`
- **Engine image** (Job `params.image`):
  `ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c`
- **Model**: `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`
- **Serving topology**: single-replica 2×H100 TP2 DP1, `max_model_len=131072`,
  `enable_prefix_caching=false`, `memory_mb=196608`, `storage_mb=262144`.

## What changed vs the baseline recipe

1. **`recipe.toml`** — 128K schema with locked `engine_args` defaults:
   `enforce_eager=false`, `max_num_seqs=64`, `enable_prefix_caching=false`,
   `enable_chunked_prefill=true`, `async_scheduling=true`, `disable_log_requests=true`,
   `quantization="fp8_per_tensor"`, `kv_cache_dtype="fp8"`, `reasoning_parser="qwen4"`,
   `tokenizer_mode="qwen4"`, `trust_remote_code=true`, `seed=17`, `generation_config="vllm"`,
   `language_model_only=true`, `gdn_prefill_backend="triton"`, `max_num_batched_tokens=131072`,
   `speculative_config={"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}`,
   `engram_config={"cpu_offload":true}`. `kv_cache_dtype` enum includes `nvfp4` (native QAT KV option).
2. **`envloop_recipe/engines/inference/cli_args.py`** — accepts `kv_cache_dtype=nvfp4` in the
   enumerated engine args.
3. **`envloop_recipe/engines/inference/serve.py`** — `kv_cache_dtype` validation accepts `nvfp4`;
   caches downloaded weights under `Path.cwd()/envloop-qwen4-model-cache` with `cache-complete.json`;
   early-exit diagnostic HTTP server (`_serve_diag`) and timing markers; adds engine flags
   `--attention-config {"indexer_kv_dtype":"fp8"}`,
   `--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}` and
   `--disable-flashinfer-autotune` (next iteration: drop the last flag for faster prefill).
4. **`envloop_recipe/engines/inference/middleware.py`** — diagnostic payload hook (`__RSIDIAG__`).
5. **`entrypoint.sh`**, **`examples/chat-completions.json`** — unchanged launcher/example contract.

## Measured result

Full frozen eval (102 requests) on 2×H100 TP2: `aggregate_output_tps_c16_min = 499.6036`
(gate `>= 500`, **miss by 0.396 tok/s**), `throughput_per_gpu_dollar = 32.067` (acceptance `>= 32`,
met), `c16_stability_ratio = 0.9657`, `ttft_p95_sec = 27.60`, `c1_output_tps = 205.13`,
`quality_dev = 20/20`, long-context exact `48/48`, `cached_tokens = 0`,
`cold_start_ready_sec = 692.24`. Because one hard gate missed, the iteration is reported as
**reject / gates failed**, not promoted. See `../rsi_loop/reports/performance.md`.

## Sources

- Task contract: `instruction.md`, `environment/protocol.json`, `tests/verify.py`.
- Qwen4 serving study: <https://arxiv.org/abs/2612.17856>.
- Qwen4 official recipe notes (MTP, Hopper flags, FP8 vs NVFP4 KV): Qwen model repository recipe snapshot.
- EnvLoop docs: <https://docs.envloop.ai>.
