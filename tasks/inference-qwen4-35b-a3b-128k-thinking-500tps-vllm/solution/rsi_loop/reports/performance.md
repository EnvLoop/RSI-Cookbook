# Qwen4-35B-A3B 128K Thinking Cold-Prefix — Roofline-90 2×H100 TP2 Evaluation

## Summary

RSI Loop `qwen4-35b-a3b-128k-roofline90-r8` optimizes `layer_inference_serving` for
`Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` under a frozen Roofline-90 protocol
(`rsi-cookbook.serving-protocol/v2`): 128K context window, explicit thinking mode (`qwen4` parser),
strict cold prefix (`enable_prefix_caching=false`, unique 128-bit nonce at byte 0), single replica on
1–2×H100.

The Roofline target `throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline
`envloop-roofline` ideal ceiling `198.2064` for the 2×H100 SXM bf16 batch-16 preset, which implies
`aggregate_output_tps_c16_min >= 2779.2501`, `ttft_p95_sec <= 4.2017`, and `c1_output_tps >= 1044.3241`.
Two measured iterations on a 2×H100 TP2 FP8-KV MTP-2 deployment reached **31.93 TPS/$** (iteration 1)
and **30.36 TPS/$** (iteration 2), i.e. **17.0% of the Roofline-90 target**, with C16 minimum
472.96–497.50 tok/s and TTFT p95 31.21–31.65 s. Stability, quality (5/5), long-context exact answers
(16/16), cold-prefix and cold-start gates passed in both iterations; the throughput, TTFT and C16
gates failed decisively, Stage 2 full evaluation was skipped per the frozen funnel, and both
iterations are recorded **reject**. The loop closed on the `stop_failure` recommendation after two
consecutive iterations without gain, with total spend **$7.047882 of $35.00** and **0 active GPU Jobs**.

## Roofline-90 Target Derivation (frozen before `rsi_new`)

Computed with `/usr/local/bin/envloop-roofline --acceptance-basis` on `Qwen/Qwen4-35B-A3B`
(bf16, 2×H100 SXM at `$7.79/GPU-hr`, `$15.58/replica-hr`, workload `batch=16, prompt=96209,
output=1390`, `--target-ratio 0.90`):

| Quantity | Value |
| --- | --- |
| Weights / KV cache / VRAM capacity | 68.8495 GB / 36.9855 GB / 160 GB (`fits_vram=true`) |
| Bottleneck | `memory_bandwidth` |
| Decode throughput bound (`decode_tps_bound`) | 3088.0557 tok/s |
| Ideal ceiling `R_ideal` | 198.2064 TPS/($/hr) (total) |
| Roofline-90 target `0.90 × R_ideal` | **178.3858 TPS/($/hr)** |
| Target aggregate throughput / per GPU | 2779.2501 tok/s / 1389.6251 tok/s |
| Prefill time bound (`eval_window_bound` 10.9835 s) | 3.7815 s |
| Batch-1 ideal ceiling / 90% target | 74.4775 / 67.0298 TPS/($/hr) |
| 1×H100 bf16 preset | infeasible (`fits_vram=false`) |

Consistent companion SLO formulas frozen in `environment/protocol.json` and `tests/verify.py`:
`aggregate_output_tps_c16_min >= 0.90 × 3088.0557 = 2779.2501`;
`ttft_p95_sec <= prefill_bound / 0.90 = 4.2017`;
`c1_output_tps >= 0.90 × 1160.3601 = 1044.3241`;
`c16_stability_min_to_mean_ratio in [0.90, 1.0]`; `quality_dev >= 0.85` with zero regression;
`cached_tokens == 0`; `cold_start_ready_sec <= 1200`.

**Reality note:** the Roofline basis models the batch-16 preset as if the window covered decode-bound
work (prefill bound 3.78 s). In the frozen benchmark, 16 concurrent cold prompts of 64K–123K tokens
(mean ~98K) require ~1.5M tokens of uncached prefill; measured aggregate prompt throughput is
~46K–55K tok/s, giving a wall time of ~42 s and TTFT p95 of ~31 s. The measured serving state is
therefore prefill-bound, ~5.6× below the throughput gate and ~7.4× above the TTFT gate. The protocol
deliverable is internally consistent and honest about gate failures; the Roofline-90 gates remain
stretch targets that are not reachable on 2×H100 under cold full-prompt prefill.

## Parameter & Optimization Diff

Candidate recipe published from `envloop/inference-qwen4-35b-a3b-vllm@bbee6eb5...`
(envloop-recipe v2.75.0, including the `CUDA_HOME`/nvcc toolchain environment):

`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`

| Parameter / Change | Base / historical r7 | Candidate (r8) | Purpose |
| --- | --- | --- | --- |
| `tensor_parallel_size` / `data_parallel_size` | 1 / 1 (single H100 probes) or DP2 | **2 / 1 (TP2, 2×H100)** | Shard weights/KV across two H100s; single replica |
| `quantization` | `fp8_per_tensor` | **`fp8_per_block`** | Online FP8 block quantization of weights |
| `kv_cache_dtype` | `auto` / `fp8` | **`fp8`** | Capacity for 16×~98K tokens; FP8 prefill faster than NVFP4 on Hopper |
| `gdn_prefill_backend` | `triton` (r7) | **`flashinfer`** | FlashInfer Gated DeltaNet prefill kernel path |
| `moe_backend` / `linear_backend` | default | **`flashinfer_cutlass` / `cutlass`** | Fused FP8 MoE and linear kernels |
| `speculative_config` | `mtp` 2 drafts | **`mtp`, `num_speculative_tokens=2`, `index_share_for_mtp_iteration=true`** | Decode speedup; MTP-2 optimal per Qwen4 report |
| `engram_config` | default (host RAM) | **`{"cpu_offload": true}`** | Keep ~20B n-gram table in host memory (`memory_mb=196608`) |
| `attention_config.indexer_kv_dtype` | default | **`fp8`** | Qwen4 indexer KV compression |
| `compilation_config` | `VLLM_COMPILE` | **`mode=0`, `cudagraph_mode=FULL_DECODE_ONLY`** | Avoid compile startup cost; decode CUDA graphs |
| `max_model_len` / `max_num_seqs` | default / default | **`131072` / `64`** | 128K context; C16 batching |
| `enable_prefix_caching` | false | **`false`** (locked) | Strict cold-prefix workload invariant |
| `enable_chunked_prefill` / `async_scheduling` | false / false | **`true` / `true`** | Long-prompt scheduling and CPU overlap |
| `reasoning_parser` / `tokenizer_mode` / `trust_remote_code` | default | **`qwen4` / `qwen4` / `true`** | Qwen4 thinking mode |
| `gpu_memory_utilization` | 0.90 | **0.94** | KV + activation headroom |
| `max_num_batched_tokens` | 131072 (r7) | **32768 default (iter 1) → 131072 job override (iter 2)** | Iteration 2 single variable: full 128K prefill chunks |
| FlashInfer autotune | disabled in r7 (`--disable-flashinfer-autotune`) | enabled in r8 (flag omitted) | Official Qwen4 recipe default |
| `recipe` | `envloop/inference-qwen4-35b-a3b-vllm@bbee6eb5` | **`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc18`** | Immutable candidate recipe |

## Measured Results (frozen bench `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c1...`)

| Metric | Historical r7 full eval (102 req) | r8 Iter 1 fast_probe | r8 Iter 2 fast_probe | Roofline-90 gate | Pass |
| --- | --- | --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | 32.0670 | 31.9321 | **30.3569** | `>= 178.3858` | FAIL |
| `tps_per_gpu` | 249.8018 | 248.7509 | **236.4804** | secondary | — |
| `aggregate_output_tps_c16_min` | 499.6036 | 497.5018 | **472.9608** | `>= 2779.2501` | FAIL |
| `c16_wall_sec` | 34.34–35.18 | 41.6963 | 42.2297 | — | — |
| `c16_stability_ratio` | 0.9657 | 1.0 (1 rep) | 1.0 (1 rep) | in `[0.90, 1.0]` | PASS |
| `ttft_p95_sec` | 27.6028 | 31.6461 | **31.2092** | `<= 4.2017` | FAIL |
| `c1_output_tps` | 205.1250 | not in Stage 1 | not in Stage 1 | `>= 1044.3241` | not evaluated |
| `c4_output_tps` | 412.3716 | not in Stage 1 | not in Stage 1 | secondary | — |
| `quality_dev` | 20/20 (1.0) | 5/5 (1.0) | **5/5 (1.0)** | `>= 0.85` zero regression | PASS |
| Long-context exact / stop / reasoning / nonempty | 48/48 | 15/16 all (1 non-stop) | **16/16 all** | all exact | PASS |
| `cached_tokens` | 0 (100 unreported) | 0 (21 unreported) | 0 (21 unreported) | `== 0` | PASS |
| `unique_nonces` / `unique_prompt_sha256` | true / true | true / true | true / true | true | PASS |
| `cold_start_ready_sec` | 692.24 | 632.0 | **533.75** | `<= 1200` | PASS |

Long-context prompts in iteration 2 spanned 65,778–123,361 tokens with mean completion 1,248.31 tokens;
quality_dev was 5/5 with no failed families; `cached_tokens == 0` is supported by unique 128-bit nonces
and unique prompt SHA-256 hashes across all 23 requests plus prefix caching disabled in the engine args
(21/23 streaming usage entries omitted `prompt_tokens_details`).

### Iteration 2 single-variable result

Changes: `max_num_batched_tokens: 32768 -> 131072` (full 128K prefill chunk) on the unchanged recipe,
with a post-READY 98,371-token warmup request (3.52 s) sent before the frozen bench.

- C16 minimum 497.50 → **472.96 tok/s (-4.93%)**; wall 41.70 → 42.23 s (+1.28%); mean completion
  tokens 1,296.5 → 1,248.31 (-3.72%); TTFT p95 31.65 → 31.21 s (-1.38%).
- The C16 drop is arithmetically driven by shorter generated completions (same token rate, less work
  per request) and is within run-to-run CSPRNG output-length variance; TTFT improved by only 0.44 s.
  No throughput gain was realized, and the iteration bundled a warmup-procedure change, so the delta
  is not attributable to `max_num_batched_tokens` alone.
- Stage 1 promotion bar `max(best_c16_min × 1.10, 2779.2501) = 2779.2501` was missed by ~5.9×, so the
  Stage 2 full 102-request evaluation was skipped per protocol and lesson `gl-d27921d392`.

## Jobs, Assets, Budget & Cleanup

| Iteration | Resource | ID / URI | Status / Cleanup | Cost |
| --- | --- | --- | --- | --- |
| 1 | Inference (attempt 1) | `job_01MAP5XCBN1AED58FKGVM2NGVM` | `failed` (node driver too old for torch cu13.2), DELETED | $0.00 |
| 1 | Inference (attempt 2) | `job_01MAP7HC1TAVMH8GS8PQJQ4K32` | `cancelled` (502506 `REPLICA_START_FAILED` after ~45m provisioning queue), DELETED | $0.00 |
| 1 | Inference (served) | `job_01MAPA2YB5JF9XJH9ST2RYZBTB` | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $3.656102 |
| 1 | Bench fast_probe | `job_01MAPAQQ3V7S59G17NSCGBYH10` | `completed` | $0.016800 |
| 2 | Inference | `job_01MAPCCWS8NCXPZZED33YMMFX1` | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $3.362047 |
| 2 | Bench fast_probe | `job_01MAPD1G0197KT0E6R7Y8X4GXM` | `completed`, score 0.472961 | $0.012933 |
| — | Recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2` | immutable | — |

Iteration 1 spend $3.672902; iteration 2 spend $3.374980; loop cumulative **$7.047882** of $35.00
(cap $10 per iteration). Iteration 2 cold start was 533.75 s (`REPLICA_REQUESTED` 10:37:07.901931Z →
first `READY` 10:46:01.649249Z; 545.17 s from job creation 10:36:56Z), below the 1200 s limit. The
inference job was stopped immediately after the bench completed (`el job stop`); final state
`cancelled` / `service_status=DELETED` / `cleanup_confirmed=true` / `active_gpu_jobs_remaining=0`.
No GPU Jobs remain active.

Iteration 2 evidence: bench artifact bucket
`envloop://artifacts/envloop/job_01MAPD1G0197KT0E6R7Y8X4GXM-trial_01MAPD1HN0Z3X9T9RGCCZ8ZBXP-outputs@6f7d20aec50a3e4444b2a0bc3e650e968797571b892a114a2d34a743d90ab6eb`,
`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/benchmark-summary.json`, and the sanitized `runs/r8-iter2.../report.json`.

## Verdict & Next Steps

- **Decision: reject** (both iterations; audit verdict reject for iteration 2; `stop_failure`
  recommendation after two consecutive iterations without gain).
- **Why:** honest TPS/$ is 30.36–31.93 against a 178.3858 Roofline-90 stretch gate (17.0%–17.9%);
  the workload is cold-prefill-bound (~31 s TTFT p95) rather than decode-bound as the batch-16
  Roofline preset assumes. Iteration 2's `max_num_batched_tokens` increase gave no throughput gain.
- **If work resumes on this task:** test a materially different intervention — e.g. publish a recipe
  variant with `gdn_prefill_backend=triton` and `--disable-flashinfer-autotune` (historical r7 reached
  TTFT p95 27.60 s / 499.60 tok/s with that family), and remove the redundant external warmup since
  the frozen bench already sends its own excluded long/short warmups. Even so, meeting the Roofline-90
  gates would require a different hardware class or workload definition, which the frozen protocol
  forbids.
- **What remains unverified:** Stage 2 full 102-request metrics (C1/C4, 3-rep C16 stability, 20-item
  quality) and zero quality regression vs a same-eval baseline (baseline was not measured on the
  frozen eval within budget). Only Stage 1 fast_probe was measured in both r8 iterations.

## Sources

- Task contract: `instruction.md`, `environment/protocol.json`, `tests/verify.py`, `solution/prepare.py`.
- Roofline acceptance basis: `/usr/local/bin/envloop-roofline --acceptance-basis` (2×H100 SXM, b16
  `prompt=96209 output=1390`, `$7.79/GPU-hr`, target ratio 0.90); frozen copy in
  `environment/protocol.json` (`roofline_basis`).
- Qwen4 official vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B> — nightly vLLM ≥0.36.0,
  `qwen4` tokenizer/reasoning parser, `indexer_kv_dtype=fp8`, MTP with `index_share_for_mtp_iteration`,
  FP8 KV, Engram CPU offload, autotune note.
- Qwen4 model card: <https://huggingface.co/Qwen/Qwen4-35B-A3B> — 35B-total/3B-active hybrid Gated
  DeltaNet + sparse attention, 1-layer MTP, thinking mode, 1M context.
- Qwen4 technical report: <https://arxiv.org/abs/2612.17856> — MTP-2 preferred over MTP-3, NVFP4
  prefill 5–9% slower than FP8 on Hopper, Engram host table size.
- vLLM optimization docs: <https://docs.vllm.ai/en/latest/configuration/optimization.html> — TP,
  chunked prefill and CUDA graph trade-offs.
- Historical r7 run (pre-Roofline-90 full eval):
  [`../runs/iter1-2xh100-tp2-fp8-opt1/README.md`](../runs/iter1-2xh100-tp2-fp8-opt1/README.md).
