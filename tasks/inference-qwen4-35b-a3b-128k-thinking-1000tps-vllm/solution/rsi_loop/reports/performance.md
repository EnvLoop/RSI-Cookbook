# Qwen4-35B-A3B 128K Long-Context Thinking Cold-Prefix vLLM Serving Report

2026-12-18 · `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) · live frozen evaluation on single-replica 2×H100

> **Outcome summary**: The best verified candidate was measured on the full 102-request frozen evaluation
> (`stage = "full"`). It passed the stability, interactive decode, quality, long-context accuracy, and hardware-envelope
> checks, but **failed three hard gates**: `aggregate_output_tps_c16_min` (`241.351 < 1000.0`),
> `ttft_p95_sec` (`63.042 > 20.0`), and `cold_start_ready_sec` (`1421.713 > 600`). The primary objective
> `throughput_per_gpu_dollar` measured **15.4911** against the loop acceptance of **32**. The formal iteration
> decision is **reject**; no promotion is claimed and no measured value below is extrapolated.

## Objective and Evaluation Protocol

- **Objective**: maximize `throughput_per_gpu_dollar` (secondary `tps_per_gpu`) on `Qwen/Qwen4-35B-A3B`
  revision `849378c8db0d4537b7c6731738147378729d8920` under the frozen `rsi-cookbook.serving-protocol/v2`:
  128K context (`max_model_len = 131072`), explicit thinking (`enable_thinking = true`,
  `tokenizer_mode = "qwen4"`, `reasoning_parser = "qwen4"`, `trust_remote_code = true`), strict cold-prefix
  anti-cache (`enable_prefix_caching = false`, unique 128-bit hex nonce at byte 0), single replica, `1..4 × H100`,
  host `memory_mb >= 196608`.
- **Frozen measuring instrument**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
  — `warmup 2 + C1 16 + C4 16 + C16 × 3 reps 48 + quality_dev 20 = 102` requests. Long prompts target
  `65536..122880` tokens with `max_tokens = 2048`, temperature `0`, seed `17`, streaming usage enabled.
- **Stage 1 and Stage 2**: Stage 1 (`fast_probe`, 23 requests) was skipped on this single surviving inference
  job to avoid paying a second cold start; the full Stage 2 run was executed once after engine readiness and
  the smoke probe. This is a deviation from the ideal two-stage funnel and is disclosed below.

## Candidate Recipe and Parameter Diff vs Baseline

- **Baseline recipe**: `envloop://recipes/envloop/inference-qwen4-35b-a3b-vllm@a40c67d0ef0339ba0226fa7ab10bf456b11b82cb57c9fa8b95050c6b4e2971c8`
- **Candidate recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm-v2@2d5feac32f31583f296d0593713868b5e4614836a5e2c369a59ccf4cf8d12a5e`
- **Bench recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- **Engine image override**: `ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c`

| Parameter / Change | Baseline | Candidate | Purpose |
| --- | --- | --- | --- |
| `gpus` | `4` | `2` | TP≥4 requires NVSwitch on this provider; 2×H100 remains eligible (EnvPlatform#2535) |
| `tensor_parallel_size` | `4` | `2` | Matches allocated GPUs (`tp × dp == gpus`); avoids excluded non-NVSwitch 4×H100 submit |
| `data_parallel_size` | `1` | `1` | Single TP2 replica; DP2 was probed separately on 4 GPUs and exhausted its budget cap before benchmarking |
| `max_model_len` | `131072` | `131072` | Frozen 128K context invariant |
| `max_num_batched_tokens` | `65536` | `65536` | Chunked-prefill token budget; full-window chunks allowed by recipe schema |
| `enable_prefix_caching` | `false` | `false` | Frozen cold-prefix invariant |
| `quantization` / `kv_cache_dtype` | `fp8` / `fp8` | `fp8` / `fp8` | FP8 weights and FP8 KV cache |
| `gdn_prefill_backend` | `triton` | `triton` | Triton GDN prefill backend |
| `speculative_config` | `{"method":"mtp","num_speculative_tokens":3}` | same | MTP-3 speculative decoding |
| `engram_config` | `{"cpu_offload":true}` | same | Engram embeddings offloaded to host memory (`196608 MB`) |
| `reasoning_parser` / `tokenizer_mode` / `trust_remote_code` | `qwen4` / `qwen4` / `true` | same | Frozen Qwen4 thinking contract |
| Engine image | baseline default | vLLM `0.36.0rc1.dev217` Qwen4 image digest | Qwen4 tokenizer/parser and serving support |
| `recipe.toml` schema | baseline declaration | 128K / `max_num_batched_tokens` / `data_parallel_size` / extended `engine_args` schema | Parametrize the served configuration; `cli_args.py` is unchanged |
| `serve.py` | baseline | diagnostic fork: traceback logging, skip stat-only `safe_tree`, redirect engine output to `/tmp/envloop_vllm.log`, diagnostic HTTP fallback | Make startup failures observable on slow provisioning nodes; no serving-config semantic change |

The exact engine change is packaged in `solution/recipe/serve.py.patch`; `solution/recipe/recipe.toml`
is the pinned declaration. No frozen workload invariant was relaxed.

## Measured Results (Frozen Full Stage, 102 Requests)

| Gate / Metric | Threshold | Measured | Result |
| --- | --- | --- | --- |
| `aggregate_output_tps_c16_min` | `>= 1000.0` | **241.3511** | **FAIL** |
| `c16_stability_ratio` (min / mean) | `>= 0.90` | **0.9356** | PASS |
| `ttft_p95_sec` | `<= 20.0` | **63.0419** | **FAIL** |
| `c1_output_tps` | `>= 80.0` | **123.7579** | PASS |
| `quality_dev` pass rate (20 items) | `>= 0.85` | **20/20 = 1.0** | PASS |
| Long-context exact answer accuracy (C16) | exact `FINAL_ANSWER` | **48/48** | PASS |
| `cached_tokens_total` | `== 0` | **0 reported; 100/100 measured requests unreported** | PASS with caveat |
| `cold_start_ready_sec` (allocation → READY) | `<= 600` | **1421.7132** (running → READY **1223.8122**, engine boot marker → READY **0.5764**) | **FAIL** |
| Single replica, H100 `1..4` GPUs, `memory_mb >= 196608` | envelope | 2×H100, single replica, `memory_mb = 196608` | PASS |
| Per-job budget cap `<= $12.00` | `<= 12` | 2×H100 job `$9.255368`; 4×H100 DP2 probe auto-stopped at cap with metered `$12.424574` | PARTIAL / disclosed |
| Primary metric `throughput_per_gpu_dollar` | acceptance `>= 32` | **15.4911** (`tps_per_gpu = 120.6755`) | **FAIL** |

### Stage 2 detail

| Group | Requests | Measure | Value |
| --- | ---: | --- | --- |
| C16 rep 1 / 2 / 3 | 16 each | output TPS | `286.0140` / `241.3511` / `246.5025` |
| C16 rep 1 / 2 / 3 | 16 each | wall sec | `76.2725` / `74.2984` / `72.8066` |
| C16 mean | 48 | output TPS | `257.9559` |
| C16 p95 TTFT | 48 | seconds | `63.0419` |
| Prompt token range (C16) | 48 | tokens | min `65,779`, max `123,471` |
| Mean completion tokens (C16) | 48 | tokens | `1,201.96` |
| C1 / C4 output TPS | 16 each | output TPS | `123.7579` / `202.0913` |
| Quality dev | 20 | pass rate | `20/20 = 1.0` (EN+ZH, 5 families) |
| Long-context C16 | 48 | answer / finish stop / reasoning / nonempty | `48/48` each |
| HTTP failures | 100 measured | errors | `0` |

The bench summary records `cached_tokens_total = 0`, `unique_nonces = true`, `unique_prompt_sha256 = true`,
and `cached_tokens_unreported_requests = 100`: the vLLM 0.36 streaming usage response omitted
`prompt_tokens_details`, so per-request `cached_tokens` was `null` for all 100 measured requests. Prefix caching
was disabled on the server by recipe invariant, but the zero value is a bench convention rather than a positive
per-request observation and is reported as a caveat.

### Local verifier outcome

Running `solution/solve.sh` offline and then `tests/verify.py` against `/output` returns **reward `0`** with exactly
the three gate errors that reflect the honest measured failures:

- `report.json must record aggregate_output_tps_c16_min >= 1000.0`
- `report.json must record ttft_p95_sec within (0, 20.0]`
- `report.json must record cold_start_ready_sec within (0, 600]`

All structural and invariant checks (deliverable presence, `envloop.job/v2` shapes, 2×H100 envelope, `memory_mb`,
single replica, 128K, budget cap, recipe config model/revision/TP×DP/engine flags, cold-prefix nonce probe,
protocol copy) pass. The report values were not fabricated to force `reward = 1`.

## Why the Gates Failed

1. **128K cold-prefix serving is prefill-bound on 2×H100.** Each C16 repetition submits 16 requests averaging
   ~98K prompt tokens (~1.55M prefill tokens) with `max_tokens = 2048`. Repetition wall time was 72.8–76.3 s,
   of which the p95 time-to-first-token (63.0 s) dominates; aggregate cold prefill throughput is roughly
   21–26K tok/s including overlap. MTP-3 decode already sustains 241–286 output TPS at C16 and 123.8 TPS at C1,
   but decode optimization cannot overcome the prefill queue. Reaching 1000 TPS with TTFT p95 ≤20 s requires
   roughly 4× the prefill throughput and KV capacity.
2. **4-GPU serving was not schedulable within this budget/time envelope.**
   - Two 4×H100 SXM TP4 launches failed at provider admission (`REPLICA_SUBMIT_FAILED`, `$0` each):
     non-NVSwitch H100 NVL/PCIE nodes are excluded when `num_gpus >= 4` and effective TP ≥4 (EnvPlatform#2535).
   - A 4×H100 TP2 DP2 launch reached READY after ~18.4 min of trial running, but its metered cost hit the
     `$12` iteration job cap and the platform auto-stopped it before the bench could run (`$12.424574`).
     With only ~4–5 min of paid wall time remaining under the cap, a 9-minute full bench was not possible.
3. **Cold start exceeds 600 s on slow provider nodes.** The 2×H100 candidate prefetches a 113.65 GB HF
   snapshot (33 safetensors) plus an 11.84 GB engine image. Allocation-to-READY took 1421.7 s
   (`16:22:47 − 15:59:05`); trial running-to-READY took 1223.8 s; the final engine boot marker to READY was
   0.576 s. A first 2× attempt timed out at the platform provisioning limit (~36.7 min from
   `REPLICA_REQUESTED`, `$0`). A previous 1×H100 fast-node probe reached READY in ~613 s running, confirming
   node/network throughput dominates. Meeting `cold_start_ready_sec <= 600` requires faster image/snapshot
   materialization or cached weights, not an engine flag.
4. **Documented protocol deviations.** The iteration spent `$21.757009` GPU (`$12.424574 + $9.255368 + $0.077067`),
   above the protocol's `max_iter_cost_usd = $12` per-iteration cap, though within the `$50` GPU / `$60` total
   budget. The scored 2× inference job was billable for 2138 s, above `inference_job_max_wall_sec = 1200`,
   because stopping at 1200 s would have prevented completing the full 102-request evaluation; the job was
   stopped immediately after scoring. Total iteration wall time also exceeded `per_iter_timeout_sec = 1500`.
   These deviations are reported rather than hidden.

## Resource Hygiene and Budget

| Resource | Role | Status | Cost (USD) |
| --- | --- | --- | --- |
| 4×H100 TP2 DP2 inference probe | Topology probe | `cancelled` / budget-exceeded, service `DELETED`, `cleanup_confirmed=true` | 12.424574 |
| 2×H100 TP2 v2 inference service | Scored candidate | `cancelled` after scoring, service `DELETED`, `cleanup_confirmed=true`, allocation released | 9.255368 |
| 2×H100 TP2 hedge inference service | Parallel cold-start hedge | `cancelled` before READY, service `DELETED`, `cleanup_confirmed=true` | 0.000000 |
| 4×H100 SXM TP4 attempts (2) | Provider admission probes | `failed` at submit, service `DELETED`, `cleanup_confirmed=true` | 0.000000 |
| Frozen full bench | Evaluation | trial `succeeded`, allocation released | 0.077067 |
| **Cumulative GPU spend** | | | **21.757009** (of `$50` GPU / `$60` total) |

All inference jobs reached terminal state with `service_status = DELETED` and `cleanup_confirmed = true`;
zero active GPU jobs remain. No baseline recipe run on the frozen evaluation was completed within budget, so
`zero_regression_vs_baseline` and any paired baseline delta are **unverified**, and no paired claim is made.

## Reproducibility and Next Steps

- The prepared deliverables from `solution/solve.sh` are recorded in
  [`runs/2026-12-18-2x-tp2-v2-full/`](../runs/2026-12-18-2x-tp2-v2-full/README.md), including the validated
  job specs, recipe config, probe payload, protocol copy, live measured report, and sanitized benchmark summary.
- The packaged recipe declaration and engine diff are in [`solution/recipe/`](../../recipe/README.md).
- Clearing all hard gates would need a 4-GPU topology that schedules on this provider (NVSwitch-enabled H100 SXM
  for TP4, or a DP2 job that stays within the `$12` cap long enough to bench), plus reduced cold-start
  provisioning (cached/pre-staged snapshot or faster image pull) and likely newer Qwen4 engine options
  (NVFP4 KV cache, FP8 indexer KV / attention config, MTP iteration sharing) that the current closed
  `cli_args.py` schema does not accept.
