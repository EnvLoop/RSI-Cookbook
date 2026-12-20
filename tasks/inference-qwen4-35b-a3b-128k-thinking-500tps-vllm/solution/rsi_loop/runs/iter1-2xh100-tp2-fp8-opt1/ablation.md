# Ablation Status — Iteration 1

No post-threshold single-variable ablation was executed: the iteration used $9.63 of its $10
cap and a 2×H100 cold start takes ~11.5 minutes, leaving no budget/time for an additional serving
deployment after the full evaluation closed. The combined change (online FP8 weights + FP8 KV +
TP2 + MTP-2 + indexer FP8 + compile mode 0 / decode-only CUDA graphs + `disable-flashinfer-autotune`)
moved C16 min from 241.35 to 499.60 (+107%) and TTFT p95 from 63.04s to 27.60s.

The C16 minimum miss is 0.396 tok/s (0.08%) against run-to-run reps of 544.50 / 499.60 / 507.97.
Planned single-variable ablations for the next iteration:
1. Remove `--disable-flashinfer-autotune` (official Qwen4 recipe notes it should be removed for
   best prefill speed) — expected to add prefill throughput with no quality change.
2. Compare `gdn_prefill_backend=triton` vs `flashinfer`.
3. Compare MTP draft counts 1 vs 2 (decode-only, affects C1 and C16 decode tail, not prefill).
4. Optionally test `kv_cache_dtype=nvfp4` only if capacity limits C16; paper reports 5–9% slower
   prefill on Hopper, so FP8 remains preferred for this uncached long-prefill workload.
