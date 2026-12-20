# Post-threshold single-knob ablation — GDN prefill backend

After the v5 candidate cleared every Stage 2 gate, one low-cost Stage 1 ablation was run to test
whether the Triton GDN prefill choice was individually required for the prefill gate.

- Parent recipe: `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@664c88083b1d8b7dcdf9ca866f688cb38e73837b63a0bdbb3344e85d7891af34`
- Ablation recipe: `envloop://recipes/research/inference-qwen38-27b-128k-thinking-vllm@47f4210b9440a862c5a067502605202364031fc20937dee13122ecc99b7d8c35`
- Single change: `gdn_prefill_backend`: `triton` -> `flashinfer`.
  All other v5 settings unchanged (FP8 weights and KV cache, CUDA graphs, MTP k=3, chunked prefill,
  `max_num_batched_tokens=131072`, `enable_prefix_caching=false`, 4×H100 single replica).
- Probe: Stage 1 `fast_probe` only (23 requests: 2 warmup, 16 C16, 5 quality_mini).
- Inference job: `job_01MA3P5E3Y1QSTT2YNXWQPWMNT` — cancelled immediately after Stage 1;
  service `DELETED`, `cleanup_confirmed=true`, allocation `released`; cold start 734.015 s; cost $9.606031.
- Bench job: `job_01MA3PZQBCSDXC8DXPPJ39RBCG` — completed; cost $0.018800.

## Ablation Stage 1 results

| Metric | v5 (triton) Stage 1 | Ablation (flashinfer) Stage 1 |
| --- | --- | --- |
| `c16_decode_output_tps_min` | 1093.0986 | 1125.6146 |
| `c16_aggregate_input_tps_min` | 32051.1018 | 33671.8765 |
| `aggregate_output_tps_c16_min` | 1027.1057 | 1059.0022 |
| `ttft_p95_sec` | 46.9573 | 44.7509 |
| `quality_mini` | 5/5 = 1.0 | 5/5 = 1.0 |
| `cached_tokens` | 0 | 0 |
| `http_failures` | 0 | 0 |
| `cold_start_ready_sec` | 787.291 | 734.015 |

The flashinfer ablation also cleared the Stage 1 probe and showed comparable-to-slightly-higher
throughput, so the v5 throughput gain cannot be attributed solely to the Triton GDN backend;
the combined FP8, CUDA-graph and MTP changes matter. The ablation was not promoted because it was
measured only at Stage 1, not on the full Stage 2 evaluation.
