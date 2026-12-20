# Qwen4-35B-A3B 128K Long-Context + Thinking + Cold-Prefix vLLM Serving Optimization

## Objective

Evolve `Qwen/Qwen4-35B-A3B` (pinned revision `849378c8db0d4537b7c6731738147378729d8920`) vLLM serving starting from `envloop/inference-qwen4-35b-a3b-vllm` on `H100` (80 GB VRAM, single replica, `1..2` GPUs, `>= 128 GiB` host RAM) to **maximize cost efficiency (`throughput_per_gpu_dollar`, acceptance `>= 64.0`; secondary `tps_per_gpu`)** while satisfying all production constraints below.

> **Model footprint note**: `Qwen/Qwen4-35B-A3B` contains approximately 57B total parameters (~35B MoE with 3B active parameters plus ~22B Engram ngram embeddings). Keep at least `128 GiB` host memory (`memory_mb >= 131072`; template requests `192 GiB` / `196608`) when Engram CPU offload is enabled, and size parallelism, precision, and Engram placement within the `1..2 × H100` (80 GB) hardware envelope.

### Immutable Workload Invariants

1. **128K context window**: `max_model_len = 131072`, long-context prompts spanning `64K-120K` tokens (`prompt_tokens + max_tokens <= 131072` with `max_tokens = 2048`).
2. **Explicit thinking enabled**: `chat_template_kwargs.enable_thinking = true` with `tokenizer_mode = "qwen4"`, `reasoning_parser = "qwen4"`, and `trust_remote_code = true`; every request must produce observable reasoning content and a nonempty final answer (`finish_reason = "stop"`).
3. **Strict cold-prefix anti-cache policy**: `enable_prefix_caching = false` on the server; every benchmark request starts at byte 0 with a unique 128-bit CSPRNG hex nonce and uniquely generated document (`cached_tokens == 0`, unique nonces and prompt SHA-256 hashes across the entire run).
4. **Fixed GPU class**: Single-replica `H100` (80 GB VRAM) only (`1 <= gpus <= 2`, `gpu_type = "H100"`, `max_replicas = 1`); do not switch GPU classes (e.g. `H200`).

### Hard Acceptance Gates

A candidate configuration is accepted only if **all** gates pass simultaneously:

| Gate | Threshold |
| --- | --- |
| Cost efficiency (`throughput_per_gpu_dollar`) | `>= 64.0` TPS / ($/hr) (primary RSI acceptance target) |
| Throughput floor (`aggregate_output_tps_c16_min`) | `>= 500.0` TPS (min across 3 consecutive C16 reps) |
| Stability (`c16_min / c16_mean`) | `>= 0.90` (within `[0.90, 1.0]`) |
| Prefill / latency SLO (`ttft_p95_sec`) | `<= 40.0` s |
| Interactive decode floor (`c1_output_tps`) | `>= 80.0` tok/s |
| Semantic quality (`quality_dev`, 20 items) | `>= 0.85` pass rate with zero regression vs baseline, plus exact long-context answer accuracy |
| Cold-prefix integrity (`cached_tokens`) | `== 0` |
| Cold-start readiness (`cold_start_ready_sec`) | `<= 1200` s (20 min to `READY`) |

### Evaluation Funnel, Cost & Time Budgets

- **Two-stage evaluation funnel**:
  1. **Stage 1 (`fast_probe`)**: `2` warmup + `16` C16 (`1` rep) + `5` mini quality items (`23` requests, `<= $3`, `~2-3 min` post-ready). Promote to Stage 2 only if Stage 1 clears the promotion bar (`>= max(best_c16_min * 1.10, 450.0)` or baseline).
  2. **Stage 2 (`full_frozen_eval`)**: Full `102` requests (`warmup 2 + C1 16 + C4 16 + C16 x 3 48 + quality_dev 20`).
- **Cost & time guardrails**:
  - Total budget: `$40.00` (`$30.00` GPU + `$10.00` agent tokens); single-iteration cap: `$10.00`.
  - Wall-clock budget: `<= 3h` total (`10800s`), `<= 45m` per iteration (`2700s`), Inference Job TTL `<= 40m` (`2400s`) with `5m` idle auto-stop.
  - Run capacity/topology preflight before launching GPU jobs; support up to `2` parallel Stage 1 probes when exploring orthogonal hypotheses; run a low-cost post-threshold ablation if multiple changes were combined to cross the threshold.
  - Stop and verify `DELETED` / `cleanup_confirmed = true` for every Inference Job immediately after each run.

## Inputs in `/workspace/environment`

- `inference.job.json`: Baseline `envloop.job/v2` Inference JobSpec template (`2 x H100`, `192 GiB` host RAM, `max_model_len = 131072`, `$10` per-job cap).
- `bench.job.json`: `envloop/bash` Bench JobSpec template supporting `stage = "fast_probe" | "full"`.
- `protocol.json`: Frozen `rsi-cookbook.serving-protocol/v2` benchmark, gate, funnel, hardware envelope, and budget contract.

## Required Deliverables in `/output`

1. `/output/inference.job.json` and `/output/bench.job.json`: Validated `envloop.job/v2` Inference (`max_model_len >= 131072`, `budget.max_cost_usd <= 10`, `1 <= gpus <= 2`, `gpu_type = "H100"`, `memory_mb >= 131072`, `scaling.max_replicas = 1`) and Bench JobSpecs.
2. `/output/recipe-config.json`: Validated vLLM serving configuration pinning `model = "Qwen/Qwen4-35B-A3B"`, `revision = "849378c8db0d4537b7c6731738147378729d8920"`, `max_model_len >= 131072`, `tensor_parallel_size * data_parallel_size == allocated_gpus`, and `engine_args` preserving `enable_prefix_caching = false`, `reasoning_parser = "qwen4"`, `tokenizer_mode = "qwen4"`, and `trust_remote_code = true`. Choose whatever serving optimizations (parallelism, quantization, Engram placement, attention/prefill backends, speculative decoding, CUDA graphs, memory utilization, download source) best optimize the objective.
3. `/output/probe-chat.json`: Deterministic `temperature = 0` smoke chat payload with `chat_template_kwargs.enable_thinking = true` and a unique 128-bit hex nonce at byte 0 of the user message (`<32-hex> REQUEST-NONCE <32-hex>`).
4. `/output/protocol.json` and `/output/report.json`: Frozen v2 protocol copy and evaluation summary recording `status = "succeeded"`, primary efficiency metrics (`tps_per_gpu`, `throughput_per_gpu_dollar`), hard-gate measurements (`aggregate_output_tps_c16_min`, `c16_stability_ratio`, `ttft_p95_sec`, `c1_output_tps`, `quality_dev`, `cached_tokens`, `cold_start_ready_sec`), and budget compliance.
