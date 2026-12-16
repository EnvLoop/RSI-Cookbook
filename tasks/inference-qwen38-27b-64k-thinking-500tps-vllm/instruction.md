# Qwen3.8-27B 64K Long-Context + Thinking + Cold-Prefix vLLM Optimization (4x H100, >= 500 TPS)

## Objective

Evolve `Qwen/Qwen3.8-27B` (pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) vLLM serving starting from `envloop/inference-qwen38-27b-vllm` under three strict production constraints:

1. **True 64K context window**: `max_model_len = 65536`, workload prompts spanning `32K-60K` tokens (`prompt_tokens + max_tokens <= 65536` with `max_tokens = 2048`).
2. **Explicit thinking enabled**: `chat_template_kwargs.enable_thinking = true` with `reasoning_parser = "qwen3"`; every request must exhibit observable reasoning content and a nonempty final answer (`finish_reason = "stop"`).
3. **Strict cold-prefix anti-cache enforcement**: `enable_prefix_caching = false` on the server, and every benchmark request starts at byte 0 with a fresh unique 128-bit CSPRNG nonce and uniquely generated long document (`cached_tokens == 0`, 102 unique nonces and prompt SHA-256 hashes per run).

Reach `aggregate_output_tps_c16_min >= 500` across three consecutive C16 repetitions while maintaining `quality_dev >= 85%` (20 items) and exact retrieval/arithmetic answer accuracy on completed long-context prompts.

## Inputs & Environment Specs

- `/workspace/environment/inference.job.json`: Single-replica `4 x H100` (`TP=4`, `16 CPU`, `128 GiB RAM`, `256 GiB storage`) `envloop.job/v2` Inference JobSpec template.
- `/workspace/environment/bench.job.json`: `envloop/bash` Bench JobSpec template driving the frozen 102-request 64K + Thinking + Cold-Prefix evaluator.
- `/workspace/environment/protocol.json`: Frozen benchmark protocol specifying prompt token targets (`32K-60K`), cold-prefix nonce rules, `enable_thinking = true`, `C1/C4/C16x3`, and `quality_dev = 20`.

## Required Deliverables in `/output`

1. `/output/inference.job.json` and `/output/bench.job.json`: Validated `envloop.job/v2` Inference (`4 x H100`, `max_model_len = 65536`) and Bench JobSpecs.
2. `/output/recipe-config.json`: Validated vLLM serving configuration pinning `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`), `tensor_parallel_size = 4`, `max_model_len = 65536`, `max_num_batched_tokens = 65536`, `quantization = "fp8"`, `kv_cache_dtype = "fp8"`, `enable_prefix_caching = false`, `enable_chunked_prefill = true`, `async_scheduling = true`, `language_model_only = true`, `reasoning_parser = "qwen3"`, `gdn_prefill_backend = "triton"`, and `speculative_config = {"method": "mtp", "num_speculative_tokens": 3}`.
3. `/output/probe-chat.json`: Deterministic `temperature = 0` chat-completion smoke payload with `chat_template_kwargs.enable_thinking = true` and a unique cold-prefix nonce at byte 0 of the user message.
4. `/output/protocol.json` and `/output/report.json`: Frozen protocol copy and status summary recording `status = "succeeded"`, verified progression (`6.09 -> 43.33 -> 114.02/118.31 [0.00 min due to gateway 503] -> 157.86 -> 599.71 TPS`), and `quality_dev = 20/20`.
