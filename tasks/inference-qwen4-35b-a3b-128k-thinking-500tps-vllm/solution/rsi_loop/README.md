# RSI-Loop Reports & Results

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`.

The task protocol was updated to **Roofline-90** (`rsi-cookbook.serving-protocol/v2`): the primary
gate `throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline `envloop-roofline` ideal
ceiling `198.2064` for a 2×H100 SXM bf16 batch-16 preset, with companion gates C16
`>= 2779.2501 tok/s`, TTFT p95 `<= 4.2017 s`, and C1 `>= 1044.3241 tok/s`. Loop
`qwen4-35b-a3b-128k-roofline90-r8` ran two measured iterations (`layer_inference_serving` v1 and v2)
on a 2×H100 TP2 FP8-KV MTP-2 deployment; both were recorded **reject** because the cold 128K-prefix
workload is prefill-bound (~30.4–31.9 TPS/$, ~31 s TTFT p95) and misses the Roofline-90 stretch gates.
Total loop spend was $7.047882 of $35.00 with 0 active GPU Jobs remaining.

- [`reports/performance.md`](reports/performance.md): Roofline-90 derivation, parameter/optimization
  diff, measured results for iterations 1 and 2 plus the historical full-eval reference, jobs, spend,
  cleanup, verdict and next steps.
- [`results/summary.json`](results/summary.json): sanitized machine-readable summary (Roofline basis
  and gates, latest iteration metrics, iteration history, job ids, spend, cleanup, sources).
- [`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/`](runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md): latest
  measured run report, frozen fast_probe summary, warmup record, validated job/config/protocol
  snapshots and the sanitized reference oracle deliverable (`report.json`).
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): historical
  pre-Roofline-90 full 102-request evaluation retained for comparison (recipe `207e2f83...`).
- [`../recipe/`](../recipe/README.md): source of the published candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`.
