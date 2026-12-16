# RSI-Loop Reports & Results

Curated, sanitized RSI-Loop iteration reports and structured summaries for `envloop/inference-qwen38-27b-128k-thinking-500tps-vllm`:

- [`reports/performance.md`](reports/performance.md): Full 5-iteration optimization write-up (6.09 → 43.33 → 114.02/118.31 → 157.86 → 599.71 min / 622.32 mean TPS on single-replica 4×H100), FlashAttention-4 + Triton GDN + MTP-3 ablation analysis, multi-replica/8×H100 scheduling findings, and gateway 503 diagnosis.
- [`results/summary.json`](results/summary.json): Sanitized machine-readable summary of all 5 iterations, metrics, quality checks, and GPU spend.
