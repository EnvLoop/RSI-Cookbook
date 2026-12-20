# Qwen4-35B-A3B 128K Thinking Cold-Prefix — 2×H100 TP2 Live Evaluation

## Summary

Iteration 1 on `layer_inference_serving` deployed the published recipe
`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@207e2f83cbc6efbee59a731ae48b157926cd322e54e672c2c253d24b4b25958a`
on a single 2×H100 TP2 replica (online FP8 weights, FP8 KV cache, MTP-2 speculation,
`max_num_batched_tokens=131072`, CUDA graphs `FULL_DECODE_ONLY`, Engram CPU offload).

The frozen 102-request `full` evaluation measured **499.6036 TPS** C16 minimum
(threshold `>= 500.0`), missing the floor by **0.396 tok/s (0.08%)**. The primary efficiency
metric `throughput_per_gpu_dollar = 32.067` met the objective acceptance `>= 32.0`, and every
other hard gate passed (stability, TTFT p95, C1 decode, quality, long-context exact answers,
cold-prefix `cached_tokens`, cold-start readiness, hardware envelope). Because one hard gate
missed, the iteration decision is **reject** and no promotion is claimed.

## Parameter & Optimization Diff (vs baseline recipe `envloop/inference-qwen4-35b-a3b-vllm@a40c67d0...`)

| Parameter / Change | Previous | Candidate | Purpose |
| --- | --- | --- | --- |
| `tensor_parallel_size` / `data_parallel_size` | `1` / `2` (DP2) | `2` / `1` (TP2) | Shard 72.7 GB BF16 + Engram across 2 H100s, fit 128K context |
| `quantization` | `fp8` | `fp8_per_tensor` | Online FP8 weight quantization, ~2× memory reduction |
| `kv_cache_dtype` | `auto` | `fp8` | Capacity for 16×~90K tokens; FP8 prefill faster than NVFP4 on Hopper |
| `speculative_config` | none | `mtp`, `num_speculative_tokens=2`, `index_share_for_mtp_iteration=true` | Decode speedup (MTP-2 preferred over MTP-3 per Qwen4 paper on H100) |
| `max_num_batched_tokens` | `default` | `131072` | Full 128K prefill chunks |
| `max_num_seqs` | `1` or default | `64` | Allow C16 batching |
| `enforce_eager` | `true` | `false` | CUDA graphs for decode |
| `enable_chunked_prefill` | `false` | `true` | Long-prompt prefill scheduling |
| `async_scheduling` | `false` | `true` | Overlap CPU scheduling |
| `engram_config` | default | `{"cpu_offload": true}` | Offload ~20B Engram embedding tables to 192 GiB host RAM |
| `attention-config.indexer_kv_dtype` | default | `fp8` | Qwen4 indexer KV cache compression |
| `compilation-config` | `VLLM_COMPILE` | `mode=0`, `cudagraph_mode=FULL_DECODE_ONLY` | Avoid compilation overhead; capture decode graphs |
| `disable-flashinfer-autotune` | `false` | `true` | Diagnostic startup reduction; official notes say remove for best prefill speed |
| `serve.py` | baseline | cwd weights cache + prefetch marker + diagnostic fallback | Reuse snapshot across restarts on the same volume; expose engine logs on startup failure |
| `cli_args.py` / `recipe.toml` | baseline | accept `nvfp4` KV enum; FP8 KV default | Keep native NVFP4 option while selecting FP8 KV |

## Measured Results (frozen `full` bench, job `job_01MA8R04AXBAT04P9JHTYK1CNW`)

| Metric | Baseline (1000tps prior run, 2×H100 TP2) | Iter 1 | Gate / Acceptance | Pass |
| --- | --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | 15.491 | **32.067** | acceptance >= 32.0 | PASS |
| `tps_per_gpu` | 120.676 | **249.802** | positive | PASS |
| `aggregate_output_tps_c16_min` | 241.351 | **499.604** | >= 500.0 | **FAIL (-0.396)** |
| C16 reps (TPS) | 286.01 / 241.35 / 246.50 | 544.50 / 499.60 / 507.97 | — | — |
| `c16_mean` | 257.956 | 517.355 | — | — |
| `c16_stability_ratio` | 0.9356 | **0.9657** | in [0.90, 1.0] | PASS |
| `c16_wall_sec` | 76.27 / 74.30 / 72.81 | 35.18 / 34.34 / 34.39 | — | — |
| `ttft_p95_sec` | 63.042 | **27.603** | <= 40.0 | PASS |
| `c1_output_tps` | 123.758 | **205.125** | >= 80.0 | PASS |
| `c4_output_tps` | 202.091 | 412.372 | — | — |
| `quality_dev` | 20/20 (1.0) | **20/20 (1.0)** | >= 0.85 | PASS |
| `long_context` exact answers | 48/48 | **48/48** | all exact | PASS |
| `cached_tokens` total | 0 (100 unreported) | **0** (100 unreported) | == 0 | PASS |
| `cold_start_ready_sec` | 1421.71 | **692.241** | <= 1200 | PASS |
| `unique_nonces` / `unique_prompt_sha256` | true / true | true / true | true | PASS |

Stage 1 `fast_probe` (job `job_01MA8QSFJ2MBVP1EYN0R381BP9`, trial `trial_01MA8QSHS4EE2H4S659Y35KBNM`):
C16 rep1 523.49 TPS (>= max(241.351×1.10, 450) = 450.0), TTFT p95 30.67s, quality 5/5;
promotion to Stage 2 was justified. Full bench reported 1 transient 503 during artifact/control
polling after results were computed; the trial completed with score 0.499604 and artifacts were
downloaded successfully.

## Jobs, Assets, Budget & Cleanup

| Resource | ID / URI | Status / Cleanup | Cost |
| --- | --- | --- | --- |
| Published Recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@207e2f83cbc6efbee59a731ae48b157926cd322e54e672c2c253d24b4b25958a` | immutable | — |
| Inference Job | `job_01MA8Q18W05D7EBBPC5QF3NA22` | `cancelled`, service `DELETED`, `cleanup_confirmed=true` at 2026-12-20T03:39:01Z | $6.422076 |
| Fast-probe Bench | `job_01MA8QSFJ2MBVP1EYN0R381BP9` | `completed` | $0.012800 |
| Full Bench | `job_01MA8R04AXBAT04P9JHTYK1CNW` | `completed` | $0.042400 |
| Earlier 2×H100 attempt | `job_01MA6964PGW9Q6RSDGPN1582K7` | `cancelled`, `DELETED` | $3.124736 |
| 1×H100 probe | `job_01MA6AH4ZJKD9ZNK6J1MTS75RN` | `completed` | $0.028933 |
| Iteration total | — | all Jobs terminal / no active GPU Jobs | **$9.630945** (< $10 iter cap, < $40 total) |

Cold start: `REPLICA_REQUESTED` 03:13:37.181828Z → first `READY` 03:25:09.422411Z =
692.241s. The job was stopped immediately after the full benchmark saved artifacts; final state
`cancelled` / `service_status=DELETED` / `cleanup_confirmed=true`. No GPU Jobs remain active.

## Ablation & Next Step

Multiple changes were combined to cross the throughput threshold and no post-threshold ablation
was run (iteration time/budget cap nearly exhausted: $9.63 / $10, ~2h40m wall). The C16 minimum
miss by 0.4 tok/s is within run-to-run variation (reps 544.5 / 499.6 / 508.0). Next iteration
should remove `--disable-flashinfer-autotune` (official Qwen4 recipe notes this flag should be
removed for best prefill speed), then test `gdn_prefill_backend=flashinfer` and MTP drafts
(1 vs 2) as single-variable ablations on the same FP8-KV config, targeting C16 min >= 520
with comfortable margin before promotion.

## Sources

- Task contract: `tasks/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm/instruction.md`,
  `environment/protocol.json`, `tests/verify.py`.
- Qwen4 official vLLM recipe (MTP config, Hopper overrides, FP8/NVFP4 KV notes): `/tmp/qwen4_recipe.yaml`
  snapshot from Qwen model repository; MTP supports 3 drafts, remove `disable-flashinfer-autotune`
  for best prefill speed.
- Qwen4 H100 serving study: <https://arxiv.org/abs/2612.17856> — NVFP4 KV prefill 5–9% slower than
  FP8 on Hopper; FP8 recommended when long uncached prefill dominates; default MTP-3 not faster
  than MTP-2 in measured cells.
- EnvLoop platform/Recipe docs: <https://docs.envloop.ai>.
