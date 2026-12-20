# Qwen3.8-27B 128K thinking vLLM serving — validated 4×H100 run (2026-12-20)

- **Task**: `envloop/inference-qwen38-27b-128k-thinking-500tps-vllm`
- **Objective title**: Optimize Qwen3.8-27B 128K thinking vLLM serving on H100 to reach 500+ decode TPS and maximize throughput per GPU dollar
- **Target layer**: `layer_inference_serving`
- **Primary metric**: `throughput_per_gpu_dollar` (maximize; acceptance `>= 15.9847`)
- **Frozen protocol**: `rsi-cookbook.serving-protocol/v2` (`protocol.json`, task version `0.3.0`)
- **Bench**: frozen 84-request Stage 2 full evaluation (`warmup 2 + C1 6 + C4 8 + C16 48 + quality_dev 20`), after Stage 1 `fast_probe` promotion
- **Status**: all hard gates passed; task verifier returned `reward = 1`, `errors = []`

This run derived its optimization independently from the public base Recipe, the frozen protocol, the task verifier, and live measurements. Deliverables are in the companion `solution/rsi_loop/results/2026-12-20-v5-validated-500tps/` directory.

## Candidate and parameter diff

- **Parent Recipe**: `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@1f17c246bf65352b3de498dfa68378afbf8388548b635ef35577296c3031d921`
- **Candidate Recipe**: `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@6a45e8afb81eb09a00036a69b716bfebe27b313605313cece38c6a5c68896b11`
- **Parameter diff**: `gpu_memory_utilization: 0.95 -> 0.94` (attempted runtime/CUDA workspace headroom)

Unchanged engine and model configuration: `Qwen/Qwen3.8-27B` revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, `max_model_len = 131072`, TP=4, DP=1, FP8 weights and FP8 KV cache, MTP speculative decoding with 3 tokens, `max_num_seqs = 32`, `enable_prefix_caching = false`, `enable_chunked_prefill = true`, `async_scheduling = true`, `max_num_batched_tokens = 131072`, `reasoning_parser = qwen3`, `enforce_eager = false`.

### Attribution caveat

Lowering `gpu_memory_utilization` from `0.95` to `0.94` is **not demonstrated** to have fixed the iteration 1 startup failure. The first v2 inference attempt failed before `READY` with a retryable `REPLICA_START_FAILED` (`REPLICA_EXECUTION_ENDED`), and an identical v2 respecification succeeded on retry. Promotion rests on the valid measured performance of the candidate, not on a causal attribution of the memory change.

## Measured results

| Metric | Result | Hard gate / acceptance | Status |
| --- | ---: | ---: | --- |
| `throughput_per_gpu_dollar` | **34.5181** | `>= 15.9847` | pass |
| `tps_per_gpu` | 269.9314 | secondary efficiency metric | — |
| `c16_decode_output_tps_min` | 1079.73 TPS | `>= 500` | pass |
| `c16_aggregate_input_tps_min` | 34031.68 TPS | `>= 30000` | pass |
| `c16_stability_ratio` | 0.9883 | `0.90 .. 1.0` | pass |
| `ttft_p95_sec` | 45.755 s | `<= 60` | pass |
| `c1_decode_output_tps` | 439.94 TPS | `>= 60` | pass |
| `cold_start_ready_sec` | 1184.0 s | `<= 1200` | pass (16 s margin; near-gate) |
| `cached_tokens` | 0 | `== 0` | pass |
| `http_failures` | 0 | `== 0` | pass |
| `quality_dev.pass_rate` | 0.95 (19/20) | `>= 0.85` | pass |

- Fast probe passed before the full run: C16 decode 1112.20 TPS, aggregate input 34264.06 TPS, TTFT p95 43.99 s, mini-quality 5/5, `cached_tokens = 0`, `http_failures = 0`.
- Performance tier: 62/62 completions emitted exactly 4096 tokens with `finish_reason = length`, `ignore_eos = true`, and observable reasoning.
- Quality tier: 19/20 passed; the single failure was a ZH `extraction_json` item whose answer did not match the expected JSON. All 20 quality requests had observable reasoning, nonempty final content, and `finish_reason = stop`.
- Cold start: an operator readiness watcher observed `READY` 1183.31 s after job creation and supplied 1184.0 s to the frozen bench evaluator; the evaluator validates the supplied value against the `1200` s gate rather than measuring readiness itself. Treat the cold-start result as marginal.
- Validation: the frozen task verifier accepted the sanitized deliverables in this run directory with `reward = 1` and zero errors.

## Budget, time, and cleanup

- **Job spend**: inference GPU `$22.1498` + bench sandbox `$0.050201` = **`$22.200001`**, within the `$30` single-iteration cap and the loop budgets (`$130` GPU / `$150` total).
- **Inference TTL**: job lifetime `2614.233 s <= 2700 s`; both inference jobs reached terminal state with service status `DELETED` and `cleanup_confirmed = true`. All bench jobs reached terminal state.
- **Wall time**: iteration elapsed `3720.099 s`, exceeding the `3000 s` per-iteration guardrail by `720.099 s` due to ~1184 s cold-start readiness plus bench submission/auth retries. This is recorded as a guardrail miss.
- Agent token spend was not itemized in EnvLoop job billing and is reported as unverified.

## Iteration history

1. **Iteration 1 (`v1`)**: 4×H100 candidate failed before `READY`; no benchmark measurement, `$0` spend, cleanup confirmed, rejected.
2. **Iteration 2 (`v2`)**: candidate served successfully and passed Stage 1 fast probe and Stage 2 full frozen evaluation; promoted with the attribution caveat and near-gate disclosures above.

## Sources

- `environment/protocol.json` — frozen workload, hard gates, evaluation funnel, budgets, and hardware envelope.
- <https://docs.vllm.ai/en/latest/configuration/optimization/> — vLLM documentation for `gpu_memory_utilization` semantics on CUDA/ROCm.
- Web search for vLLM Qwen3.8-27B 128K FP8-KV TP4 MTP startup pitfalls found no model-specific failure report; the observed failure was a retryable generic replica start failure, not evidenced OOM.

## Files in this run

`deliverables` are stored at `solution/rsi_loop/results/2026-12-20-v5-validated-500tps/`:

- `inference.job.json`
- `bench.job.json`
- `recipe-config.json`
- `probe-chat.json`
- `protocol.json`
- `report.json`
