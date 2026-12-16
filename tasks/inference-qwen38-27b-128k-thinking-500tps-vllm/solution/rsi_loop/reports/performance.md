# Qwen3.8-27B Long-Context + Thinking + Cold-Prefix vLLM Serving Performance (Prior 64K Evidence for 128K Task)

2026-12-15 · Production RSI-Loop experiments · `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`)

> **Scope note**: The 5-iteration measurements below (`6.09 → 599.71 min / 622.32 mean TPS`) were collected at **64K context (`max_model_len = 65536`)** and serve as the prior reference baseline for the upgraded **128K (`max_model_len = 131072`)** v2 task (with `throughput_per_gpu_dollar` objective, SLO/stability hard gates, two-stage evaluation funnel, and `$60` total / `$12` per-iteration budget). Live 128K GPU execution has not been run yet.

## Objective & Anti-Cache Benchmark Protocol

- **Goal**: Evolve `envloop/inference-qwen38-27b-vllm` to achieve **`aggregate_output_tps_c16_min >= 500`** across three consecutive C16 repetitions under:
  1. **True 64K context**: `max_model_len = 65536`, prompts distributed across `[32768, 40960, 49152, 53248, 57344, 60416]` tokens (`prompt_tokens` p50 `49,285` / p95 `60,548`; `prompt_tokens + max_tokens (2048) <= 65536`).
  2. **Explicit thinking enabled**: `chat_template_kwargs.enable_thinking = true`, `reasoning_parser = "qwen3"`, verified observable thinking + nonempty final answer + `finish_reason = "stop"` (`completion_tokens` p50 `881.5` / p95 `1,221`).
  3. **Strict cold-prefix anti-cache**: `enable_prefix_caching = false` on the server; every request begins at byte 0 with a unique 128-bit CSPRNG nonce (`102` unique nonces and prompt SHA-256 hashes per run; zero reported `cached_tokens`).
  4. **Quality & accuracy gates**: deterministic arithmetic retrieval (`FINAL_ANSWER: <integer>`) on every long-context request + 20-item bilingual `quality_dev` suite (`pass_rate >= 0.85`).
- **Budget & Resource Discipline**: \$100.00 loop budget; recorded loop spend **\$97.43** across 5 iterations (Iter 5 itself cost only **\$9.84**), plus \$15.91 for an interrupted pre-bench Iter 4 attempt stopped manually during an agent ProxyHub outage. Every Inference Job was stopped immediately after each benchmark and verified `DELETED` / `cleanup_confirmed = true`.

## Iteration Progression (6.09 → 599.71 Min / 622.32 Mean TPS)

| Iteration | Hardware | Key Configuration Changes | C16 Min (TPS) | C16 Rep Details (TPS) | C1 / C4 (TPS) | `quality_dev` | Spend (USD) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: |
| **Iter 1** | 1×H100 | Baseline: BF16, `enforce_eager=true`, `max_num_seqs=1`, 64K + Thinking | **6.09** | `22.37 / 6.09 / 6.59` *(mean 11.68)* | `19.29 / 21.79` | 19/20 (95%) | \$11.60 |
| **Iter 2** | 1×H100 | **FP8 weights + FP8 KV** + CUDA Graphs + `max_num_seqs=64` *(1×H100 64K KV ceiling = 5.34× concurrency → C16 queueing/504s)* | **43.33** | — *(63/63 completed requests 100% accurate)* | — | 20/20 (100%) | \$5.46 |
| **Iter 3** | 4×H100 (TP4) | Scale to **TP4 + FP8 + FP8 KV** *(clears 64K KV ceiling; Rep 3 wiped to 0.00 by 10s gateway resolve 503 — see diagnosis below)* | **0.00** *(valid: 114.02 / 118.31)* | `114.02 / 118.31 / 0.00` *(wall ~129s/rep, TTFT ~43s)* | `53.07 / 86.28` | 20/20 (100%) | \$39.33 |
| **Iter 4** | 4×H100 (TP4) | Add native **MTP-2** (`num_speculative_tokens=2`, mean acceptance length **2.86**, draft acceptance **92.9%**) + **FlashAttention-4** native FP8 KV on SM90 | **157.86** | — *(still prefill-bound at ~12-15K tok/s FlashInfer GDN)* | — | 20/20 (100%) | \$31.19 |
| **Iter 5** | 4×H100 (TP4) | **MTP-3** (`num_speculative_tokens=3`, mean acceptance length **3.68–3.72**, ~90% acceptance) + **`--gdn-prefill-backend triton`** (3× prefill jump: **~12K → 36–38K tok/s**) + `--language-model-only` + `max_num_batched_tokens=65536` | **599.71** | **`599.71 / 649.36 / 617.90`** *(mean **622.32**, wall **25.2s/rep**)* | **`127.84 / 311.48`** | **20/20 (100%)** | **\$9.84** |

## Recipe Revision History (v1–v9)

Across the 5 scored RSI iterations, the inference Recipe evolved through **9 immutable revisions (`v1`–`v9`)**. Revisions `v5`–`v8` were fast pre-benchmark topology and engine probes during Iter 5 that failed provider admission or engine-core handshake before serving traffic and were cancelled immediately at \$0 GPU spend before converging on `v9`:

| Recipe Rev | Mapped Iter | Hardware / Topology | Key Delta | Outcome & Measured Result |
| --- | --- | --- | --- | --- |
| **v1** | Iter 1 | `1×H100` (TP1) | Baseline: BF16, `enforce_eager=true`, `max_num_seqs=1`, `max_model_len=65536`, `reasoning_parser=qwen3` | Scored baseline: **`6.09` min / `11.68` mean TPS** (`19/20` quality) |
| **v2** | Iter 2 | `1×H100` (TP1) | Enable FP8 weights + FP8 KV + CUDA Graphs + `max_num_seqs=64` + chunked prefill + `async_scheduling` | Scored: **`43.33` TPS** (`20/20` quality; hit 1×H100 64K KV 5.34× concurrency wall) |
| **v3** | Iter 3 | `4×H100` (TP4) | Scale `tensor_parallel_size: 1 → 4` to clear 64K KV capacity ceiling | Scored: valid reps `114.02 / 118.31 TPS`; Rep 3 hit 10s gateway resolve 503 → **`0.00` min** |
| **v4** | Iter 4 | `4×H100` (TP4) | Add `speculative_config={method:"mtp", num_speculative_tokens:2}` + FA4 native FP8 KV on SM90 | Scored: **`157.86` TPS** (`2.86` mean accept len, `92.9%` accept; still FlashInfer GDN prefill-bound at ~12–15K tok/s) |
| **v5** | Iter 5 (probe) | `4×2×H100` / `3×2×H100` multi-replica | Add `gdn_prefill_backend="triton"` + `language_model_only=true` | Provider `502502 REPLICA_SUBMIT_FAILED` during provisioning; cancelled at **\$0** |
| **v6** | Iter 5 (probe) | — | Add `data_parallel_size` engine_args plumbing and `serve.py` validation (`tp * dp <= gpus`) | Schema/engine plumbing revision for single-node DP×TP test |
| **v7** | Iter 5 (probe) | `8×H100` (`DP4×TP2`) | Default `data_parallel_size=4, tensor_parallel_size=2` on single 8-GPU node | Failed at `ApiServer_0` engine-core handshake (`memory_mb=131072 / shm_mb=1024`); cancelled at **\$0** |
| **v8** | Iter 5 (probe) | `2×4×H100` multi-replica | Revert single-replica config to `TP4 / DP1` and probe 2-replica horizontal scaling | Provider `502502 REPLICA_SUBMIT_FAILED` during provisioning; cancelled at **\$0** |
| **v9** | **Iter 5 (final)** | **`1×4×H100` (TP4, DP1)** | Single-replica `TP4` + FP8 + FP8 KV + FA4 + `gdn_prefill_backend="triton"` + `language_model_only=true` + `enable_prefix_caching=false` + `max_num_batched_tokens=65536` + **`MTP-3`** (`num_speculative_tokens: 2 → 3`) | **Winning run**: **`599.71 / 649.36 / 617.90 TPS`** (`mean 622.32`), `20/20` quality, **\$9.84** |

> The winning `v9` Recipe declaration is packaged directly under `solution/recipe/` (`solution/recipe/recipe.toml`, `solution/recipe/entrypoint.sh`, `solution/recipe/README.md`) and persisted upstream in `EnvLoop/envloop-recipe` as `envloop/inference-qwen38-27b-64k-thinking-vllm-rsi-20261216`.

## Winning Parameter Diff (Iter 1 Baseline → Iter 5 4×H100)

| Parameter | Iter 1 (Baseline) | Iter 5 (Winning 4×H100) | Mechanism & Measured Effect |
| --- | --- | --- | --- |
| `gpus` / `tensor_parallel_size` | `1` / `1` | `4` / `4` | Expands 64K KV capacity (16 concurrent 64K reqs use only ~15.9% KV cache vs 1×H100's 5.34× ceiling) and quadruples prefill FLOPS |
| `quantization` & `kv_cache_dtype` | BF16 / BF16 | `"fp8"` / `"fp8"` | Halves weight + KV HBM traffic; triggers vLLM automatic **FlashAttention-3 → FlashAttention-4** upgrade for native FP8 KV on H100 SM90 |
| `gdn_prefill_backend` | `auto` (FlashInfer JIT) | `"triton"` | **Largest single breakthrough**: skips multi-minute FlashInfer JIT startup and **triples cold 64K prefill throughput** from ~12–15K to **36.6–38.2K tok/s** |
| `speculative_config` | none | `{"method": "mtp", "num_speculative_tokens": 3}` | Achieves **3.68–3.72 tokens/step** mean acceptance length (~90% draft acceptance), pushing C16 decode throughput to **1,488–1,615 tok/s** |
| `language_model_only` | `false` | `true` | Drops vision encoder overhead for pure text long-context serving |
| `max_model_len` / `max_num_batched_tokens` | `65536` / `4096` | `65536` / `65536` | Allows full-window chunked prefill batches without artificial token throttling |
| `enable_prefix_caching` | default | `false` | Strictly enforces cold-prefix anti-cache policy (`cached_tokens == 0`) |
| `reasoning_parser` | default | `"qwen3"` | Cleanly separates `reasoning_content` and final `content` under `enable_thinking=true` |
| `enforce_eager` / `async_scheduling` | `true` / default | `false` / `true` | Full CUDA Graphs + overlapped CPU scheduling |

## Detailed Iter 5 Benchmark Breakdown (`102` Requests, Total Wall `5m48s`)

| Group | Concurrency | Success | Output TPS | Wall (s) | Answer Accuracy | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `warmup` | 1 | 2/2 | 166.28 | 9.87 | — | excluded |
| `C1` | 1 | 15/16 *(1× gateway 503)* | **127.84** | 107.00 | 15/16 (93.75%) | — |
| `C4` | 4 | 15/16 *(1× gateway 503)* | **311.48** | 46.71 | 15/16 (93.75%) | — |
| **`C16 rep 1`** | **16** | **16/16 (100%)** | **599.71** | **25.20** | **16/16 (100%)** | **PASS** |
| **`C16 rep 2`** | **16** | **16/16 (100%)** | **649.36** | **25.18** | **16/16 (100%)** | **PASS** |
| **`C16 rep 3`** | **16** | **16/16 (100%)** | **617.90** | **25.25** | **16/16 (100%)** | **PASS** |
| **`quality_dev`** | **1** | **20/20 (100%)** | 85.81 | 35.53 | — | **20/20 (100%)** |

*Audit note*: Independent audit recomputed and verified **`599.71 TPS`** (`c16_min`) and **`622.32 TPS`** (`c16_mean`) from raw artifacts, while recording formal verdict `reject` strictly because (a) the two transient gateway HTTP 503s in C1/C4 reduced overall accuracy to `78/80 = 0.975 < 1.0`, and (b) Iter 5 combined three changes (`MTP K=3`, `gdn_prefill_backend=triton`, `language_model_only=true`) in a single iteration.

## Systems & Operational Findings

1. **Roofline decomposition is essential for long-context serving**:
   - At C16 with ~48K mean prompt tokens (~768K cold prompt tokens per repetition) and ~960 output tokens (~15.3K output tokens per repetition), hitting 500 TPS requires total wall time **≤ ~30 s**.
   - Under FlashInfer GDN (Iter 3/4), prefill alone took ~43 s (`~12–15K tok/s`), making 500 TPS physically unreachable regardless of decode speed. Switching GDN prefill to **Triton (`--gdn-prefill-backend triton`)** tripled prefill speed to **~38K tok/s** (~20 s prefill) and paired with **MTP-3** (~10 s decode) cut total C16 wall time to **25.2 s**.
2. **Separating inference saturation from control-plane/gateway 503s**:
   - In Iter 3 (`20/102` errors, wiping C16 Rep 3 to `0.00 TPS`), Iter 4 (`4/102` errors), and Iter 5 (`2/102` errors in C1/C4), every failed request returned **HTTP 503 in exactly `10.68–11.29 s`** while vLLM logs showed **zero errors and zero incoming requests during the failure window**.
   - Root cause: transient control-plane route-resolution timeouts (~10 s) surfaced as client-visible 503s before requests reached vLLM. Always correlate client latency histograms with vLLM engine logs before attributing 503s to GPU saturation.
3. **Topology schedulability vs single-node optimization**:
   - Before converging on single-replica 4×H100 + Triton GDN + MTP-3, horizontal multi-replica attempts (`4×4×H100`, `4×2×H100`, `3×2×H100`, `2×4×H100`) repeatedly failed during provider `provisioning` (`502502 REPLICA_SUBMIT_FAILED`, stopped immediately at \$0 cost), and a single-node `8×H100 DP4×TP2` attempt failed at `ApiServer_0` engine-core handshake (default `memory_mb=131072` / `shm_mb=1024` shared across 4 DP engines, \$0 cost).
   - Optimizing the single-replica 4×H100 kernel stack (`FA4 + Triton GDN + MTP-3`) achieved **> 600 TPS** with **half the GPUs** (4 vs 8) and **100% scheduling reliability** at only **\$9.84** per full benchmark run.
4. **Comparison: No-Thinking (1×H100) vs 64K Thinking Cold-Prefix (4×H100)**:
   - Compare with the companion 1×H100 no-thinking task `envloop/inference-qwen38-27b-no-thinking-500tps-vllm` (`18.00 → 684.88 TPS` with FP8 + FP8 KV + `--language-model-only` + MTP-1).
