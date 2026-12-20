# Qwen3.8-27B 128K Long-Context + Thinking + Cold-Prefix vLLM Serving Optimization

## Objective

Evolve `Qwen/Qwen3.8-27B` (pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) vLLM serving starting from `envloop/inference-qwen38-27b-vllm` on `H100` (80 GB VRAM, single replica, `1..2` GPUs) to **maximize cost efficiency (`throughput_per_gpu_dollar`, acceptance `>= 32.0`; secondary `tps_per_gpu`)** while satisfying all production constraints below.

### Immutable Workload Invariants

1. **128K context window**: `max_model_len = 131072`, long-context prompts spanning `64K-120K` tokens (`prompt_token_targets = [65536, 81920, 98304, 106496, 114688, 122880]`, `prompt_tokens + max_tokens <= 131072`).
2. **Explicit thinking enabled & separated `perf` / `quality` output policies**:
   - `chat_template_kwargs.enable_thinking = true` with `reasoning_parser = "qwen3"` on every request.
   - **`perf` tier (fixed 4K decode length)**: `ignore_eos = true`, `max_tokens = 4096`, `min_tokens = 4096` (no `stop` sequences). Every `perf` request must emit `completion_tokens == 4096`, `finish_reason = "length"`, and observable `reasoning` content. Because `max_tokens` covers `reasoning + content` combined, final `content` may be empty on `perf` requests.
   - **`quality` tier (natural completion)**: `ignore_eos = false`, `max_tokens = 8192`. Every `quality` request must produce observable `reasoning` content, a nonempty final `content`, and `finish_reason = "stop"`.
3. **Strict cold-prefix anti-cache policy**: `enable_prefix_caching = false` on the server; every benchmark request starts at byte 0 with a unique 128-bit CSPRNG hex nonce and uniquely generated document (`cached_tokens == 0`, unique nonces and prompt SHA-256 hashes across the entire run).

### Hard Acceptance Gates

A candidate configuration is accepted only if **all** gates pass simultaneously:

| Gate | Threshold |
| --- | --- |
| Cost efficiency (`throughput_per_gpu_dollar`) | `>= 32.0` TPS / ($/hr) (primary RSI acceptance target) |
| C16 decode throughput (`c16_decode_output_tps_min`) | `>= 500.0` tok/s (min across 3 consecutive C16 reps, decode-only) |
| C16 cold prefill throughput (`c16_aggregate_input_tps_min`) | `>= 16000.0` tok/s (aggregate cold input tokens/s on `<= 2` H100) |
| Stability (`c16_min / c16_mean`) | `>= 0.90` (and `<= 1.0`) |
| Prefill / latency SLO (`ttft_p95_sec`) | `<= 100.0` s |
| Interactive decode floor (`c1_decode_output_tps`) | `>= 60.0` tok/s (decode-only) |
| Semantic quality (`quality_dev`, 20 items) | `>= 0.85` pass rate with zero regression vs baseline, observable reasoning, nonempty content, `finish_reason = "stop"` |
| Cold-prefix integrity | `cached_tokens == 0` |
| Cold-start readiness | `<= 1200` s (20 min to `READY`) |

Also record end-to-end `aggregate_output_tps_c16_min` as a reference metric alongside `c16_decode_output_tps_min` and `c16_aggregate_input_tps_min`.

### Evaluation Funnel, Cost & Time Budgets

- **Two-stage evaluation funnel**:
  1. **Stage 1 (`fast_probe`)**: `2` warmup + `16` C16 (`1` rep) + `5` mini quality items (`23` requests, target `<= $3`). Promote to Stage 2 only if Stage 1 clears the promotion bar (`>= max(best_c16_decode_min * 1.10, 450.0)` or baseline).
  2. **Stage 2 (`full_frozen_eval`)**: `84` requests (`warmup 2 + C1 6 + C4 8 [2 reps] + C16 48 [3 reps] + quality_dev 20`).
- **Cost & time guardrails**:
  - Total budget: `$75.00` (`$60.00` GPU + `$15.00` agent tokens); single-iteration cap: `$15.00`.
  - Wall-clock budget: `<= 4h` total (`14400s`), `<= 60m` per iteration (`3600s`), Inference Job TTL `<= 45m` (`2700s`) with `5m` idle auto-stop.
  - Run capacity/topology preflight before launching GPU jobs; support up to `2` parallel Stage 1 probes when exploring orthogonal hypotheses; run a low-cost post-threshold ablation if multiple changes were combined to cross the threshold.
  - Stop and verify `DELETED` / `cleanup_confirmed = true` for every Inference Job immediately after each run.

## Inputs in `/workspace/environment`

- `inference.job.json`: Baseline `envloop.job/v2` Inference JobSpec template (`2x H100`, `max_model_len = 131072`, `$15` per-job cap).
- `bench.job.json`: `envloop/bash` Bench JobSpec template supporting `stage = "fast_probe" | "full"`.
- `protocol.json`: Frozen `rsi-cookbook.serving-protocol/v2` benchmark, gate, funnel, and budget contract.

## Required Deliverables in `/output`

1. `/output/inference.job.json` and `/output/bench.job.json`: Validated `envloop.job/v2` Inference (`max_model_len >= 131072`, `budget.max_cost_usd <= 15`, `1 <= gpus <= 2`, `gpu_type = "H100"`, `scaling.max_replicas = 1`) and Bench JobSpecs.
2. `/output/recipe-config.json`: Validated vLLM serving configuration pinning `model = "Qwen/Qwen3.8-27B"`, `revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"`, `max_model_len >= 131072`, `tensor_parallel_size * data_parallel_size` matching allocated GPUs, and `engine_args` preserving `enable_prefix_caching = false` and `reasoning_parser = "qwen3"`. Choose whatever serving optimizations (parallelism, quantization, attention/prefill backends, speculative decoding, CUDA graphs, memory utilization, download source) best optimize the objective.
3. `/output/probe-chat.json`: Deterministic `temperature = 0` smoke chat payload with `chat_template_kwargs.enable_thinking = true` and a unique 128-bit hex nonce at byte 0 of the user message.
4. `/output/protocol.json` and `/output/report.json`: Frozen v2 protocol copy and evaluation summary recording `status = "succeeded"`, primary efficiency metrics (`tps_per_gpu`, `throughput_per_gpu_dollar`), hard-gate measurements (`c16_decode_output_tps_min`, `c16_aggregate_input_tps_min`, `aggregate_output_tps_c16_min`, `c16_stability_ratio`, `ttft_p95_sec`, `c1_decode_output_tps`, `cold_start_ready_sec`, `cached_tokens`, `http_failures`, `perf`, `quality_dev`), and budget compliance.
