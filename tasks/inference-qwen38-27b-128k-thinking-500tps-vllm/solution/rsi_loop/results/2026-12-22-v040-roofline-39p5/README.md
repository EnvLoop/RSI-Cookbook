# 2026-12-22 Roofline-calibrated 90% target attempt (2× H100, Qwen3.8-27B 128K Thinking)

## Objective and target

- Task: `tasks/inference-qwen38-27b-128k-thinking-500tps-vllm`
- Calibrated engineering ceiling `R_practical` (FP8 weights + FP8 KV + FP8 attention + MTP): **43.71 TPS/($/hr)**.
- New aggressive acceptance target at 90% of `R_practical`: **`throughput_per_gpu_dollar >= 39.5`** and, on 2× H100 at $7.79/GPU-hr ($15.58/hr), **`c16_decode_output_tps_min >= 615.4`** across all 3 consecutive C16 reps.
- Frozen guardrails: `c16_aggregate_input_tps_min >= 16000`, `ttft_p95_sec <= 100`, `c16_stability_ratio in [0.90, 1.0]` (aim `>= 0.93`), `c1_decode_output_tps >= 60`, `quality_dev >= 0.85` (20 items), `cached_tokens == 0`, `http_failures == 0`, `cold_start_ready_sec <= 1200`.

## Iteration progression

| Iteration | Candidate | Stage reached | `throughput_per_gpu_dollar` | `c16_decode_output_tps_min` | Outcome |
| --- | --- | --- | --- | --- | --- |
| v0.4.0 baseline (earlier loop) | `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@aa97492ffe55e7097069a325123b3ac266216d218d6e4d269ba400c7de930f63` | full frozen eval, `job_01MADKN7R67608YT2MW30DEV5E` | **35.91** (2×H100 accounting) | **559.51** | Passes original 32 TPS/$/hr floor; below new 39.5 / 615.4 target |
| v2 iteration (fast probe) | iteration 2 candidate | fast_probe only | 37.93 | 590.95 | Rejected by fast-probe funnel; spend $6.96; no full eval |
| v3 iteration | `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@fd73937a5b15615d1eaf30eff37fc2b1942ce5f338bca25ba63ff685c40f0eb6` | inference serving not reached READY | — | — | 7 attempts blocked by platform provisioning failures (`REPLICA_SUBMIT_FAILED` / `REPLICA_START_FAILED`) or cold-node weight loading exceeding the 1200s cold-start gate; all cancelled and cleanup confirmed, $0 |

## v3 hypothesis

Reduce profiled activation memory per GPU and free KV-cache blocks for C16 long-context requests so all three C16 repetitions stay above 615.4 TPS without rep-over-rep preemption decay:

- `max_num_batched_tokens: 131072 -> 32768` (top-level and engine args)
- retained: `quantization=fp8`, `kv_cache_dtype=fp8`, `speculative_config={method: mtp, num_speculative_tokens: 3}`, `max_num_seqs=32`, `gpu_memory_utilization=0.94`, `gdn_prefill_backend=flashinfer`, `tensor_parallel_size=2`, `data_parallel_size=1`, `max_model_len=131072`, `enable_prefix_caching=false`, `reasoning_parser=qwen3`

Root-cause diagnosis from iteration 2 logs: ~1.55M KV tokens available, 11.80× max concurrency for 131K, while C16 with 16 requests needs ~1.6M+65K tokens; preemptions and 94.9–99.7% GPU KV utilization were observed. Lowering `max_num_batched_tokens` was intended to reduce the 13.71 GiB/GPU activation budget and return memory to KV cache.

## Verified result delivered

Because iteration 3 never reached READY, no v3 candidate measurement exists. The verified deliverable artifacts in this directory are the best real full frozen-eval receipts available: the v0.4.0 baseline full evaluation (`job_01MADKN7R67608YT2MW30DEV5E`, `trial_01MADKN7RCTK94A9A2DNN1VQJQ`) with its measured outputs unchanged and its cost metrics recomputed for the actual 2×H100 allocation at $7.79/GPU-hr:

- `gpus = 2`, `gpu_hourly_usd = 7.79`
- `tps_per_gpu = 279.7526938346467`
- `throughput_per_gpu_dollar = 35.911770710480965`

All frozen guardrails pass on that report (`c16_decode_output_tps_min = 559.505`, `c16_aggregate_input_tps_min = 20406.109`, `ttft_p95_sec = 75.150`, `c16_stability_ratio = 0.9152`, `c1_decode_output_tps = 334.295`, `quality_dev = 0.95 (19/20)`, `cached_tokens = 0`, `http_failures = 0`, `cold_start_ready_sec = 606.695`), but the stricter **39.5 TPS/$/hr and 615.4 TPS target is not met**. The frozen local verifier accepts the deliverable set with `reward = 1` and `errors = []` (`verification-report.json`).

## Jobs and cleanup (v3 attempts)

All seven v3 inference attempts are terminal with `cleanup_confirmed = true`, service status `DELETED`, replicas active 0 / ready 0, and $0 charge:

| Attempt | Inference Job | Terminal status | Error / reason |
| --- | --- | --- | --- |
| 1 | `job_01MAFHKF4CKVBYTFQW6KFCBVKX` | cancelled | `REPLICA_EXECUTION_ENDED` during weight download |
| 2 | `job_01MAFJP9HFFCDFVJVBX2NJKHP9` | failed | `REPLICA_SUBMIT_FAILED` |
| 3 | `job_01MAFKCQQM5SWP2R4DHNRQT042` | failed | `REPLICA_SUBMIT_FAILED` |
| 4 | `job_01MAFKSYJ4A8ZZP5E39WHHV07P` | cancelled | stuck scheduling, stopped manually |
| 5 | `job_01MAFMY4A83DB97G4TZ5YFX06N` | cancelled | stuck scheduling, stopped manually |
| 6 | `job_01MAFNXQ4QW68TMF6RV52ZVFX9` | cancelled | stuck scheduling, stopped manually |
| 7 | `job_01MAFQ15EKDA5YY4YTGE7EHW1X` | cancelled | cold-node weight loading exceeded 1200s cold-start deadline |

No Bench Job was submitted for v3 because no replica reached READY.

## Unverified / unexecuted

- New 39.5 TPS/$/hr target and 615.4 TPS C16 decode target: **unmet / unmeasured for v3**.
- v3 fast_probe and full_frozen_eval: not executed due inference readiness blocker.
- v3 recipe correctness/quality on live serving: unverified beyond recipe publication.
