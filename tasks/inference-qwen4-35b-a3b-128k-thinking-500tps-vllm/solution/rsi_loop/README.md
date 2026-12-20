# RSI-Loop Reports & Results

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`:

- [`reports/performance.md`](reports/performance.md): live full frozen-eval report for the 2×H100 TP2
  FP8-KV MTP-2 candidate — parameter diff, gate table, spend, cleanup, ablation notes and next steps.
- [`results/summary.json`](results/summary.json): sanitized machine-readable summary (job ids, metrics,
  spend, cleanup, sources).
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): measured run report,
  raw benchmark summary, and validated job/config/protocol snapshots.
