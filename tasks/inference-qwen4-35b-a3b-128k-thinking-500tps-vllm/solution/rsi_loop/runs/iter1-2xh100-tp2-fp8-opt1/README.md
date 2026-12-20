# Iteration 1 — 2×H100 TP2 FP8 KV MTP-2 (`job_01MA8Q18W05D7EBBPC5QF3NA22`)

- **Recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@207e2f83cbc6efbee59a731ae48b157926cd322e54e672c2c253d24b4b25958a`
- **Inference Job**: `job_01MA8Q18W05D7EBBPC5QF3NA22` (2×H100 TP2 DP1, 196608 MB host RAM,
  `release_on_finish=false`, `max_cost_usd=10`)
- **Stage 1 fast_probe**: `job_01MA8QSFJ2MBVP1EYN0R381BP9`, trial `trial_01MA8QSHS4EE2H4S659Y35KBNM`
  — C16 rep1 523.49 TPS, TTFT p95 30.67s, quality 5/5, promoted.
- **Stage 2 full**: `job_01MA8R04AXBAT04P9JHTYK1CNW`, trial `trial_01MA8R06H4N3P9WDCQBQ3RME6N`
  — 102 requests, score 0.499604.
- **Outcome**: 7/8 hard gates pass; `aggregate_output_tps_c16_min = 499.6036 < 500.0` (miss 0.396
  tok/s). Primary metric `throughput_per_gpu_dollar = 32.067 >= 32.0` met. Decision: **reject**
  (gate failure), not promoted.
- **Cold start**: 692.240583 s (`REPLICA_REQUESTED` → first `READY`).
- **Cleanup**: `el job stop` issued at 03:37–03:38Z; final status `cancelled`,
  `service_status=DELETED`, `cleanup_confirmed=true`, finished 2026-12-20T03:39:01Z.
  All iteration GPU Jobs terminal; 0 active GPU Jobs remain.

Files:
- `report.json` — honest computed report with gate checks and budget/cleanup evidence.
- `benchmark-summary.json` — raw stage-2 evaluation summary.
- `inference.job.json`, `bench.job.json` — actual job specs used.
- `recipe-config.json`, `probe-chat.json`, `protocol.json` — deliverable snapshots.
- `ablation.md` — ablation status and next hypothesis.
