# Serving optimization run — Qwen3.8-27B 128K thinking (2026-12-18)

- Task: `envloop/inference-qwen38-27b-128k-thinking-500tps-vllm` (protocol `0.3.0`, schema `rsi-cookbook.serving-protocol/v2`)
- Recipe: `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@664c88083b1d8b7dcdf9ca866f688cb38e73837b63a0bdbb3344e85d7891af34`
- Bench recipe: `envloop://recipes/research/qwen38-128k-thinking-bench@7fd120909f8c069037bc27098df3358e5096db19af218c7c377a4e42b1b76fd6`
- Profile: `research/qwen38-128k-thinking-bench-auth@v7`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Hardware: 4×H100 80GB, single replica, 128K context
- Verifier: `tests/verify.py` → reward `1` with zero errors

The six validated deliverables (`inference.job.json`, `bench.job.json`, `recipe-config.json`,
`probe-chat.json`, `protocol.json`, `report.json`) are in this run directory. Workspace-specific
identifiers are replaced with placeholders; live run job IDs are listed below only as public
run evidence.

## Parameter diff vs baseline

- `enforce_eager`: `true` -> `false` (CUDA graphs)
- `quantization`: `none` -> `fp8` (online FP8 weights)
- `kv_cache_dtype`: `auto` -> `fp8`
- `gdn_prefill_backend`: `flashinfer` -> `triton`
- `speculative_config`: `none` -> `{"method": "mtp", "num_speculative_tokens": 3}`
- `enable_prefix_caching`: `vllm default` -> `false`
- `enable_chunked_prefill`: `false` -> `true`
- `async_scheduling`: `false` -> `true`
- `max_num_batched_tokens`: `default` -> `131072`
- `max_model_len`: `4096` -> `131072`
- `tensor_parallel_size`: `1` -> `4`
- `gpu_memory_utilization`: `0.90` -> `0.94`

## Stage 2 (`full_frozen_eval`, 84 requests) results

| Metric | Value | Gate |
| --- | --- | --- |
| `c16_decode_output_tps_min` | 1047.2903 tok/s | >= 500 pass |
| `c16_aggregate_input_tps_min` | 31986.0613 tok/s | >= 30000 pass |
| `aggregate_output_tps_c16_min` | 976.2620 tok/s | reference |
| `c16_stability_ratio` | 0.974706 | 0.90–1.0 pass |
| `ttft_p95_sec` | 48.4211 s | <= 60 pass |
| `c1_decode_output_tps` | 487.2077 tok/s | >= 60 pass |
| `quality_dev` | 19/20 = 0.95, zero regression, reasoning observable, nonempty content, finish_reason stop | >= 0.85 pass |
| `cached_tokens` | 0 | == 0 pass |
| `http_failures` | 0 | == 0 pass |
| `cold_start_ready_sec` | 787.291 s | <= 1200 pass |
| `tps_per_gpu` | 261.8226 | secondary |
| `throughput_per_gpu_dollar` | 33.481149 | primary |

Stage 1 (`fast_probe`, 23 requests) on the same inference job: c16 decode 1093.10 tok/s,
cold input 32051.10 tok/s, TTFT p95 46.96 s, quality_mini 5/5, gate pass.

## Jobs, cleanup and spend

| Job | Role | Status | Cost |
| --- | --- | --- | --- |
| `job_01MA3M1WZMN7FT1AE6T144Y5NG` | Inference serving | cancelled after scoring; service `DELETED`, `cleanup_confirmed=true`, allocation `released` | $15.131599 |
| `job_01MA3MTNJD2EKYQ7T93M11A66H` | Stage 1 fast_probe bench | completed | $0.022400 |
| `job_01MA3N794MWYW1BHWXX88JHFWW` | Stage 2 full_frozen_eval bench | completed | $0.058400 |

Iteration 3 observed cost: $15.212399 (within $30 per-iteration cap). No inference endpoints or
GPU allocations remain active.

## Post-threshold ablation

See `ablation.md` in this directory.
