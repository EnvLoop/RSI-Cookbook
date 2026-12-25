# r8 iteration 2 — 2×H100 TP2 FP8-KV MTP2 fast_probe (Roofline-90)

Stage 1 `fast_probe` run from RSI Loop `qwen4-35b-a3b-128k-roofline90-r8`
(iteration 2, target layer `layer_inference_serving` v2). Single variable vs iteration 1:
`max_num_batched_tokens: 32768 -> 131072` on the unchanged published recipe
`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`.
A post-READY long-context warmup request (98,371 prompt tokens, 3.52s) was sent before the
frozen bench to trigger shape-specific Triton/FlashInfer JIT outside the timed window.

## Frozen instrument

- Bench recipe: `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Stage `fast_probe`: 2 warmup + 16 C16 (`c16` rep 1) + 5 `quality_dev` = 23 requests
- Inference job: `job_01MAPCCWS8NCXPZZED33YMMFX1` (`trial_01MAPCD0SJSA18Z1JR4QTGQ6G1`)
- Bench job: `job_01MAPD1G0197KT0E6R7Y8X4GXM` (`trial_01MAPD1HN0Z3X9T9RGCCZ8ZBXP`), reward.txt 0.472961
- Evaluation summary SHA-256: `0721303c2c6c2521c0ab16c5389bd4d0926e89b7ea0bed358fd2ba495048a47c`

## Measured results

| Metric | Value | Roofline-90 gate | Pass |
| --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | **30.3569** TPS/($/hr) | `>= 178.3858` | false |
| `aggregate_output_tps_c16_min` | 472.9608 tok/s (wall 42.230s) | `>= 2779.2501` | false |
| `tps_per_gpu` | 236.480 tok/s | secondary | — |
| `ttft_p95_sec` | 31.209 s | `<= 4.2017` | false |
| `c16_stability_ratio` | 1.0 | in `[0.90, 1.0]` | true |
| `quality_dev` | 5/5 (1.0) | `>= 0.85` | true |
| `c1_output_tps` | not evaluated in Stage 1 | `>= 1044.3241` | not evaluated |
| `cached_tokens` | 0 (21/23 usage entries omitted `prompt_tokens_details`; unique nonces and prompt SHA-256 true) | `== 0` | true |
| `cold_start_ready_sec` | 533.75 s (REPLICA_REQUESTED -> READY; 545.17 s from job creation) | `<= 1200` | true |

Long-context: 16/16 requests with exact answer, `finish_reason=stop`, reasoning content and
nonempty final answer; prompt tokens 65,778..123,361; mean completion 1,248.31 tokens.

Stage 1 promotion bar `max(best_c16_min * 1.10, 2779.2501)` = 2779.2501 was not met, so the
Stage 2 full frozen eval (102 requests) was skipped per protocol.

## Jobs, spend, cleanup

- Inference `job_01MAPCCWS8NCXPZZED33YMMFX1`: created 10:36:56Z, scheduled 10:39:32Z, READY
  10:46:01Z, stopped after bench, terminal `cancelled` 10:50:52Z, `service_status=DELETED`,
  replicas active=0 ready=0, `cleanup_confirmed=true`, cost `$3.362047`.
- Bench `job_01MAPD1G0197KT0E6R7Y8X4GXM`: `completed` 10:49:52Z, cost `$0.012933`.
- Iteration total `$3.374980`; loop cumulative `$7.047882` of `$35` budget.

## Files

- [`report.json`](report.json): sanitized machine-readable report matching the oracle deliverable.
- [`benchmark-summary.json`](benchmark-summary.json): sanitized copy of `evaluation/summary.json`.
- [`warmup.json`](warmup.json): post-READY long-context warmup result (no eval content).
- [`inference.job.json`](inference.job.json), [`bench.job.json`](bench.job.json): validated JobSpecs used.
- [`recipe-config.json`](recipe-config.json), [`probe-chat.json`](probe-chat.json), [`protocol.json`](protocol.json): deliverables.
