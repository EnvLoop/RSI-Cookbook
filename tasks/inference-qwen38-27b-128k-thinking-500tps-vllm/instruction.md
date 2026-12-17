# Qwen3.8-27B 128K Long-Context + Thinking + Cold-Prefix vLLM Serving Optimization

## Objective

Evolve `Qwen/Qwen3.8-27B` (pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) vLLM serving starting from `envloop/inference-qwen38-27b-vllm` on `H100` (80 GB VRAM, single replica, `1..4` GPUs) to **maximize cost efficiency (`throughput_per_gpu_dollar`, secondary `tps_per_gpu`)** while satisfying all production constraints below.

### Immutable Workload Invariants

1. **128K context window**: `max_model_len = 131072`, long-context prompts spanning `64K-120K` tokens (`prompt_tokens + max_tokens <= 131072` with `max_tokens = 2048`).
2. **Explicit thinking enabled**: `chat_template_kwargs.enable_thinking = true` with `reasoning_parser = "qwen3"`; every request must produce observable reasoning content and a nonempty final answer (`finish_reason = "stop"`).
3. **Strict cold-prefix anti-cache policy**: `enable_prefix_caching = false` on the server; every benchmark request starts at byte 0 with a unique 128-bit CSPRNG hex nonce and uniquely generated document (`cached_tokens == 0`, unique nonces and prompt SHA-256 hashes across the entire run).

### Hard Acceptance Gates

A candidate configuration is accepted only if **all** gates pass simultaneously:

| Gate | Threshold |
| --- | --- |
| Throughput floor (`aggregate_output_tps_c16_min`) | `>= 500.0` TPS (min across 3 consecutive C16 reps) |
| Stability (`c16_min / c16_mean`) | `>= 0.90` |
| Prefill / latency SLO (`ttft_p95_sec`) | `<= 20.0` s |
| Interactive decode floor (`c1_output_tps`) | `>= 80.0` tok/s |
| Semantic quality (`quality_dev`, 20 items) | `>= 0.85` pass rate with zero regression vs baseline, plus exact long-context answer accuracy |
| Cold-prefix integrity | `cached_tokens == 0` |
| Cold-start readiness | `<= 600` s (10 min to `READY`) |

### Evaluation Funnel, Cost & Time Budgets

- **Two-stage evaluation funnel**:
  1. **Stage 1 (`fast_probe`)**: `2` warmup + `16` C16 (`1` rep) + `5` mini quality items (`23` requests, `< $2`, `~1-2 min`). Promote to Stage 2 only if Stage 1 clears the promotion bar (`>= max(best_c16_min * 1.10, 450.0)` or baseline).
  2. **Stage 2 (`full_frozen_eval`)**: Full `102` requests (`warmup 2 + C1 16 + C4 16 + C16 x 3 48 + quality_dev 20`).
- **Cost & time guardrails**:
  - Total budget: `$60.00` (`$50.00` GPU + `$10.00` agent tokens); single-iteration cap: `$12.00`.
  - Wall-clock budget: `<= 3h` total (`10800s`), `<= 25m` per iteration (`1500s`), Inference Job TTL `<= 20m` (`1200s`) with `5m` idle auto-stop.
  - Run capacity/topology preflight before launching GPU jobs; support up to `2` parallel Stage 1 probes when exploring orthogonal hypotheses; run a low-cost post-threshold ablation if multiple changes were combined to cross the threshold.
  - Stop and verify `DELETED` / `cleanup_confirmed = true` for every Inference Job immediately after each run.

## Inputs in `/workspace/environment`

- `inference.job.json`: Baseline `envloop.job/v2` Inference JobSpec template (`max_model_len = 131072`, `$12` per-job cap).
- `bench.job.json`: `envloop/bash` Bench JobSpec template supporting `stage = "fast_probe" | "full"`.
- `protocol.json`: Frozen `rsi-cookbook.serving-protocol/v2` benchmark, gate, funnel, and budget contract.

## Required Deliverables in `/output`

1. `/output/inference.job.json` and `/output/bench.job.json`: Validated `envloop.job/v2` Inference (`max_model_len >= 131072`, `budget.max_cost_usd <= 12`, `1 <= gpus <= 4`, `gpu_type = "H100"`) and Bench JobSpecs.
2. `/output/recipe-config.json`: Validated vLLM serving configuration pinning `model = "Qwen/Qwen3.8-27B"`, `revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"`, `max_model_len >= 131072`, `tensor_parallel_size` within allocated GPUs, and `engine_args` preserving `enable_prefix_caching = false` and `reasoning_parser = "qwen3"`. Choose whatever serving optimizations (parallelism, quantization, attention/prefill backends, speculative decoding, CUDA graphs, memory utilization, download source) best optimize the objective.
3. `/output/probe-chat.json`: Deterministic `temperature = 0` smoke chat payload with `chat_template_kwargs.enable_thinking = true` and a unique 128-bit hex nonce at byte 0 of the user message.
4. `/output/protocol.json` and `/output/report.json`: Frozen v2 protocol copy and evaluation summary recording `status = "succeeded"`, primary efficiency metrics (`tps_per_gpu`, `throughput_per_gpu_dollar`), hard-gate measurements (`aggregate_output_tps_c16_min`, `c16_stability_ratio`, `c1_output_tps`, `quality_dev`), and budget compliance.
