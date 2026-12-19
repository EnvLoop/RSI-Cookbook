# Scored run — Qwen4-35B-A3B 128K thinking, 2×H100 TP2 v2 (2026-12-18)

- Task: `envloop/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm` (protocol `rsi-cookbook.serving-protocol/v2`)
- Recipe: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm-v2@2d5feac32f31583f296d0593713868b5e4614836a5e2c369a59ccf4cf8d12a5e`
- Baseline recipe: `envloop://recipes/envloop/inference-qwen4-35b-a3b-vllm@a40c67d0ef0339ba0226fa7ab10bf456b11b82cb57c9fa8b95050c6b4e2971c8`
- Bench recipe: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Image override: `ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c`
- Hardware: single-replica 2×H100 (TP2, DP1), `memory_mb = 196608`, 128K context

The validated deliverables (`inference.job.json`, `bench.job.json`, `recipe-config.json`,
`probe-chat.json`, `protocol.json`, `report.json`) are in this directory, together with a sanitized copy
of the frozen benchmark summary (`benchmark-summary.json`). Workspace-specific identifiers and live
job/trial identifiers are replaced or omitted; the measured numbers are the live frozen-evaluation values.

## Parameter diff vs baseline

- `gpus`: `4` -> `2` (TP≥4 requires NVSwitch on this provider; 2×H100 remains eligible)
- `tensor_parallel_size`: `4` -> `2`
- `data_parallel_size`: `1` -> `1`
- `max_model_len`: `131072` -> `131072`
- `max_num_batched_tokens`: `65536` -> `65536`
- `enable_prefix_caching`: `false` -> `false`
- `quantization`: `fp8` -> `fp8`; `kv_cache_dtype`: `fp8` -> `fp8`
- `gdn_prefill_backend`: `triton` -> `triton`
- `speculative_config`: `{"method":"mtp","num_speculative_tokens":3}` -> same
- `engram_config`: `{"cpu_offload":true}` -> same
- `reasoning_parser` / `tokenizer_mode` / `trust_remote_code`: `qwen4` / `qwen4` / `true` -> same
- Engine image: baseline default -> vLLM 0.36.0rc1.dev217 Qwen4 image digest
- Recipe declaration: 128K / `max_num_batched_tokens` / `data_parallel_size` / extended `engine_args` schema
  (`cli_args.py` unchanged); `serve.py` diagnostic fork (startup logging + diagnostic fallback; no serving
  semantics change).

## Frozen full evaluation results (102 requests, stage = "full")

| Metric | Value | Gate |
| --- | --- | --- |
| `aggregate_output_tps_c16_min` | 241.3511 tok/s | >= 1000 FAIL |
| `aggregate_output_tps_c16_reps` | 286.0140 / 241.3511 / 246.5025 | — |
| `c16_mean` | 257.9559 tok/s | — |
| `c16_stability_ratio` | 0.935629 | >= 0.90 PASS |
| `c16_wall_sec` | 76.2725 / 74.2984 / 72.8066 | — |
| `ttft_p95_sec` | 63.0419 s | <= 20 FAIL |
| `c1_output_tps` | 123.7579 tok/s | >= 80 PASS |
| `c4_output_tps` | 202.0913 tok/s | — |
| `quality_dev` | 20/20 = 1.0 | >= 0.85 PASS (zero regression vs baseline unverified) |
| Long-context C16 | 48/48 exact answer, finish_stop, reasoning observed, nonempty | PASS |
| `cached_tokens` | 0 reported; 100/100 measured requests unreported (`prompt_tokens_details` absent) | PASS with caveat |
| `cold_start_ready_sec` | 1421.7132 allocation→READY; 1223.8122 running→READY; 0.5764 engine boot→READY | <= 600 FAIL |
| `tps_per_gpu` | 120.6755 | secondary |
| `throughput_per_gpu_dollar` | 15.4911 | acceptance >= 32 FAIL |

Stage 1 (`fast_probe`) was skipped on the single surviving service to avoid a second cold start; the
full frozen evaluation ran once after readiness and the nonce smoke probe.

## Jobs, cleanup and spend

| Role | Status | Cost (USD) |
| --- | --- | ---: |
| 4×H100 TP2 DP2 inference probe | cancelled at budget cap; service DELETED; cleanup confirmed | 12.424574 |
| 2×H100 TP2 v2 inference service | cancelled after scoring; service DELETED; cleanup confirmed; allocation released | 9.255368 |
| 2×H100 TP2 hedge service | cancelled before READY; service DELETED; cleanup confirmed | 0.000000 |
| 4×H100 SXM TP4 probes (2) | failed at provider admission; service DELETED; cleanup confirmed | 0.000000 |
| Frozen full bench | trial succeeded; allocation released | 0.077067 |
| **Total GPU spend** | | **21.757009** |

No inference endpoints or GPU allocations remain active. The combined iteration spend of $21.757009
exceeded the protocol's `$12` per-iteration cap (but stayed within the `$50` GPU / `$60` total budget);
the 4×DP2 probe was auto-stopped at its `$12` budget cap with a $0.424574 metering overshoot; and the
scored 2× job was billable for 2138 s to finish the full evaluation (exceeding the 1200 s protocol TTL).
These deviations are disclosed in `report.json` and the performance report.

## Local verifier

`solution/solve.sh` followed by `tests/verify.py` returns **reward = 0** with exactly the three honest
hard-gate failures (`aggregate_output_tps_c16_min`, `ttft_p95_sec`, `cold_start_ready_sec`); every
structural and invariant check passes. No metric was altered to make the verifier pass.

## Ablation

See [`ablation.md`](ablation.md): no post-threshold ablation was run because the candidate did not clear
the threshold.
