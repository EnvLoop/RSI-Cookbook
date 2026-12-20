# Post-threshold ablation — not run

The protocol's `require_post_threshold_ablation` applies only after a candidate clears the threshold.
The verified 2×H100 TP2 v2 candidate measured `aggregate_output_tps_c16_min = 241.3511` (gate `>= 1000.0`),
`ttft_p95_sec = 63.0419` (gate `<= 20.0`), and `cold_start_ready_sec = 1421.7132` (gate `<= 600`), so it did
not clear the threshold and no ablation was run.

No further single-variable iteration was started within the remaining wall-clock and GPU budget because:

- every additional candidate on this provider requires a fresh 10–25+ min cold start of the 113.65 GB HF
  snapshot plus 11.84 GB image, followed by a ~9 min full benchmark, and
- the plausible prefill/TTFT lever (4×H100 TP4 SXM) was not schedulable on non-NVSwitch allocations, while
  4×H100 TP2 DP2 exhausted the `$12` per-job cap before benchmarking.

A future iteration would test one variable at a time on a schedulable 4-GPU topology: (a) TP4 vs TP2 DP2,
(b) speculative/GDN prefill options already allowed by the closed schema, and (c) newer Qwen4 engine flags
(NVFP4 KV cache, FP8 indexer KV / attention config, MTP iteration sharing) once `cli_args.py` admits them.
