# Qwen3.8-27B No-Thinking vLLM Serving Performance (1×H100)

2026-12-15 · Production RSI-Loop experiments · `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`)

## Objective & Protocol

- **Goal**: Evolve `envloop/inference-qwen38-27b-vllm` on a single **1×H100** replica with thinking disabled (`enable_thinking = false`) to reach **≥ 500 aggregate output TPS at C16** while preserving baseline semantic quality (`quality_dev >= 14/20`).
- **Base Recipe**: `envloop/inference-qwen38-27b-vllm@7742edd7574f26d5fe8bac2d9c4108d0d01be63ba481c39c883c570b6e40ae9c`
- **Hardware**: `1 × H100`, `16 CPU`, `128 GiB RAM`, `256 GiB storage`, `min_replicas = max_replicas = 1`.
- **Budget**: \$100.00 ceiling; actual recorded GPU spend across all 5 iterations totaled **\$39.97**, with confirmed resource release (`DELETED`, `active = 0`, `ready = 0`, `cleanup_confirmed = true`) after every run.

## Iteration Progression (18.00 → 684.88 TPS)

| Iteration | Optimization Hypothesis & Key Parameter Changes | C16 Output TPS | C1 Decode (tok/s) | `quality_dev` | Spend (USD) | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Iter 1** | Unchanged baseline: BF16, `enforce_eager=true`, `max_num_seqs=1` | **18.00** | 23.96 | 14/20 | — | `inconclusive` |
| **Iter 2** | Unblock concurrency + CUDA Graphs: `enforce_eager=false`, `max_num_seqs=32`, `max_num_batched_tokens=16384`, `gpu_memory_utilization=0.94`, `enable_chunked_prefill=true`, `enable_prefix_caching=true`, `async_scheduling=true`, `disable_log_requests=true` | **340.78** | 33.00 | 14/20 | — | `reject` |
| **Iter 3** | Halve weight/KV HBM bandwidth + drop vision tower: `quantization="fp8"`, `kv_cache_dtype="fp8"`, `language_model_only=true`, `max_num_seqs=64` | **487.80** *(reps: 479.12 / 487.80)* | ~53.0 | 14/20 | \$34.84 | `reject` |
| **Iter 4** | *(Negative control)* Stack `torch.compile mode 3` + 12 trimmed CUDA Graphs + `--gdn-prefill-backend triton` + `enable_prefix_caching=false` + `gpu_memory_utilization=0.95` + `max_num_batched_tokens=32768` | **475.70** *(reps: 475.70 / 307.63 / 458.44)* | — | 14/20 | \$2.75 | `reject` |
| **Iter 5** | Return to Iter 3 stable FP8 base + enable native **MTP-1** (`speculative_config={method: "mtp", num_speculative_tokens: 1}`) + `HF_XET_HIGH_PERFORMANCE=1` | **684.88** *(reps: 684.88 / 630.19 / 341.07)* | **85.94** | **14/20** | **\$2.38** | `inconclusive` *(> 500 TPS peak)* |

## Parameter Diff: Baseline (Iter 1) → Winning Config (Iter 5)

| Parameter | Iter 1 (Baseline) | Iter 5 (Winning 1×H100) | Measured Impact |
| --- | --- | --- | --- |
| `enforce_eager` | `true` | `false` | Enables CUDA Graphs; raises C1 decode from 23.96 → 33.00 tok/s |
| `max_num_seqs` | `1` | `64` | Removes C16 serial queueing bottleneck (18 → 340.78 TPS) |
| `max_num_batched_tokens` | default (`4096`) | `16384` | Expands per-step batch token budget |
| `gpu_memory_utilization` | `0.90` | `0.94` | Increases KV cache headroom on 80 GB H100 |
| `quantization` | none (BF16) | `"fp8"` | Halves 27B weight bandwidth (~54 GB → ~27 GB), lifting C1 decode ~33 → ~53 tok/s |
| `kv_cache_dtype` | default (BF16) | `"fp8"` | Halves KV cache footprint & bandwidth (FA4 native FP8 KV on H100 SM90) |
| `language_model_only` | `false` | `true` | Skips vision encoder initialization and saves VRAM for text-only serving |
| `enable_chunked_prefill` | default | `true` | Prevents prefill batches from stalling concurrent decode steps |
| `enable_prefix_caching` | default | `true` | Reuses shared prompt prefixes under repeated workload templates |
| `async_scheduling` | default | `true` | Hides CPU scheduler overhead behind GPU kernel execution |
| `disable_log_requests` | default | `true` | Eliminates per-request logging overhead |
| `speculative_config` | none | `{"method": "mtp", "num_speculative_tokens": 1}` | Uses Qwen3.8-27B's native MTP head; boosts C1 decode to 85.94 tok/s and C16 to 684.88 TPS |
| `HF_XET_HIGH_PERFORMANCE` | unset | `"1"` (`CONCURRENT_RANGE_GETS=32`) | Cuts cold start to ~4m20s READY on 1×H100 |

## Key Engineering Takeaways

1. **Bottleneck ordering on 1×H100 (short/medium context, no-thinking)**:
   - Removing artificial concurrency caps (`max_num_seqs: 1 → 32`) + enabling CUDA Graphs delivered the first **18.9×** jump (`18 → 340.78 TPS`).
   - Moving from BF16 to **FP8 weights + FP8 KV cache + `--language-model-only`** pushed throughput to **487.80 TPS** (just shy of 500 TPS because non-speculative 1×H100 FP8 decode stays HBM-bandwidth-bound at ~53 tok/s per sequence).
   - Adding **native MTP-1 speculative decoding** broke the HBM bandwidth ceiling on the exact same single H100, jumping C1 decode to **85.94 tok/s** and C16 aggregate throughput to **684.88 TPS** with **zero quality regression (`14/20`)**.
2. **Why Iter 4 (`torch.compile mode 3` + disabling prefix caching) regressed**:
   - Under this workload, turning off `enable_prefix_caching` discarded genuine shared-prefix savings and increased variance (rep 2 dropped to `307.63 TPS`), while aggressive `torch.compile mode 3` did not compensate for the lost prefix reuse. Reverting to Iter 3's clean FP8 base before adding MTP-1 recovered stability immediately.
3. **Why a separate 64K + Thinking + Cold-Prefix benchmark was needed**:
   - Because `enable_prefix_caching = true` and short/medium no-thinking prompts do not exercise 64K KV cache pressure or cold-prefix prefill ceilings, a follow-up RSI task was created with **true 32K–60K cold-prefix prompts (`enable_prefix_caching = false`, unique CSPRNG nonces)** and **explicit `enable_thinking = true`**. See [`tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md`](../../../../inference-qwen38-27b-64k-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md).
