# RSI-Loop Reports & Results

Curated, sanitized RSI-Loop iteration reports and structured summaries for
`envloop/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm`:

- [`reports/performance.md`](reports/performance.md): Live frozen-evaluation report for the verified 2×H100 TP2
  candidate recipe — parameter diff, full 102-request gate table, cold-start and topology findings, budget and
  cleanup evidence, and why throughput, TTFT and cold-start gates were not met.
- [`results/summary.json`](results/summary.json): Sanitized machine-readable summary of iteration 1, gate checks,
  topology attempts, and GPU spend.
- [`runs/2026-12-18-2x-tp2-v2-full/`](runs/2026-12-18-2x-tp2-v2-full/README.md): Validated deliverables and
  measured run report for the best verified candidate.
