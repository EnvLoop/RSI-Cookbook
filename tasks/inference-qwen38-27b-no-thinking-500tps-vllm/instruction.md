# Qwen3.8-27B No-Thinking vLLM Serving Optimization (1x H100, >= 500 TPS)

## Objective

Evolve the `Qwen/Qwen3.8-27B` (pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) vLLM serving Recipe starting from `envloop/inference-qwen38-27b-vllm` on a single `1 x H100` GPU with thinking disabled (`chat_template_kwargs.enable_thinking = false`) to reach `aggregate_output_tps_c16 >= 500` while maintaining baseline semantic quality (`quality_dev >= 14/20`).

Prepare validated `envloop.job/v2` Inference and Bench JobSpecs, the optimized vLLM engine configuration (`FP8` weights + `FP8` KV cache + `--language-model-only` + native `MTP-1` speculative decoding + CUDA Graphs + `max_num_seqs = 64`), and a deterministic `enable_thinking = false` probe payload in `/output`. When authorized for live GPU execution, publish versioned Recipes under the same Recipe family, run the frozen C1/C4/C16 + `quality_dev` benchmark, and immediately stop and verify cleanup of every Inference Job after each run.

## Inputs & Environment Specs

- `/workspace/environment/inference.job.json`: Single-replica `1 x H100` (`16 CPU`, `128 GiB RAM`, `256 GiB storage`) `envloop.job/v2` Inference JobSpec template.
- `/workspace/environment/bench.job.json`: `envloop/bash` Bench JobSpec template driving the frozen throughput and quality suite against the active Inference endpoint.
- `/workspace/environment/protocol.json`: Frozen evaluation protocol (`enable_thinking = false`, `C1/C4/C16` concurrency tiers, `temperature = 0`, `seed = 17`, `quality_dev = 20` items, acceptance threshold `>= 500` aggregate output TPS at C16).

## Required Deliverables in `/output`

1. `/output/inference.job.json` and `/output/bench.job.json`: Validated `envloop.job/v2` Inference and Bench JobSpec files.
2. `/output/recipe-config.json`: Validated vLLM serving optimization configuration declaring `model = "Qwen/Qwen3.8-27B"`, `revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"`, `tensor_parallel_size = 1`, `quantization = "fp8"`, `kv_cache_dtype = "fp8"`, `language_model_only = true`, `enforce_eager = false`, `max_num_seqs = 64`, and `speculative_config = {"method": "mtp", "num_speculative_tokens": 1}`.
3. `/output/probe-chat.json`: Deterministic `temperature = 0` chat-completion smoke payload with `chat_template_kwargs.enable_thinking = false`.
4. `/output/protocol.json` and `/output/report.json`: Frozen benchmark protocol copy and status summary recording `status = "succeeded"` and the verified reference progression (`18 -> 340.78 -> 487.80 -> 475.70 -> 684.88 TPS`).
