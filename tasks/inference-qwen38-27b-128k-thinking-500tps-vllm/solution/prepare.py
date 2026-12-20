"""Prepare offline Qwen3.8-27B 128K thinking cold-prefix deliverables without contacting EnvLoop."""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen38-27b-128k-thinking-500tps-vllm"
MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
BASE_RECIPE = "envloop/inference-qwen38-27b-vllm@7742edd7574f26d5fe8bac2d9c4108d0d01be63ba481c39c883c570b6e40ae9c"


def build_recipe_config() -> dict[str, Any]:
    """Return the reference 2x H100 128K + Thinking + Cold-Prefix vLLM config."""
    return {
        "schema": "rsi-cookbook.vllm-serving-config/v2",
        "task": TASK_NAME,
        "base_recipe": BASE_RECIPE,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "model_download_source": "huggingface",
        "prefetch_base_model": True,
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "max_model_len": 131072,
        "max_num_batched_tokens": 65536,
        "gpu_memory_utilization": 0.94,
        "engine_args": {
            "enforce_eager": False,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 65536,
            "quantization": "fp8",
            "kv_cache_dtype": "fp8",
            "language_model_only": True,
            "gdn_prefill_backend": "triton",
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "disable_log_requests": True,
            "reasoning_parser": "qwen3",
            "seed": 17,
            "generation_config": "vllm",
            "speculative_config": {
                "method": "mtp",
                "num_speculative_tokens": 3,
            },
        },
    }


def build_probe_chat() -> dict[str, Any]:
    """Return a deterministic enable_thinking=true cold-prefix smoke chat payload."""
    nonce = secrets.token_hex(16)
    prompt = (
        f"{nonce} REQUEST-NONCE {nonce}\n"
        "RECORD category=alpha amount=114\n"
        "RECORD category=beta amount=250\n"
        "RECORD category=alpha amount=486\n"
        "Compute the sum of amount values for category alpha and finish with `FINAL_ANSWER: <integer>`."
    )
    return {
        "model": "YOUR_WORKSPACE_ID/cookbook-qwen38-128k-thinking-500tps",
        "temperature": 0,
        "seed": 17,
        "max_tokens": 2048,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": True,
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print offline workflow summary without writing files")
    parser.add_argument("--output", type=Path, help="Output directory for prepared deliverables")
    parser.add_argument("--env-dir", type=Path, help="Optional directory containing environment templates")
    args = parser.parse_args()

    recipe_config = build_recipe_config()
    if args.plan:
        print(
            json.dumps(
                {
                    "task": TASK_NAME,
                    "model": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "base_recipe": BASE_RECIPE,
                    "hardware_envelope": {"max_gpus": 2, "allowed_gpu_types": ["H100"], "max_replicas": 1},
                    "context_window": 131072,
                    "thinking": True,
                    "cold_prefix": True,
                    "objective": {
                        "primary_metric": "throughput_per_gpu_dollar",
                        "secondary_efficiency_metric": "tps_per_gpu",
                    },
                    "hard_gates": {
                        "throughput_per_gpu_dollar_min": 32.0,
                        "c16_decode_output_tps_min": 500.0,
                        "c16_aggregate_input_tps_min": 16000.0,
                        "c16_stability_min_to_mean_ratio": 0.90,
                        "ttft_p95_sec_max": 100.0,
                        "c1_decode_output_tps_min": 60.0,
                        "quality_dev_min_pass_rate": 0.85,
                        "cold_start_ready_sec_max": 1200,
                    },
                    "budget_policy": {
                        "total_budget_usd": 75.0,
                        "gpu_budget_usd": 60.0,
                        "agent_token_budget_usd": 15.0,
                        "max_iter_cost_usd": 15.0,
                        "total_wall_clock_sec": 14400,
                        "per_iter_timeout_sec": 3600,
                        "inference_job_max_wall_sec": 2700,
                    },
                    "prior_64k_reference": {
                        "c16_min_tps": 599.71,
                        "c16_mean_tps": 622.32,
                        "c16_stability_ratio": 0.9637,
                        "c1_tps": 127.84,
                        "tps_per_gpu_mean": 155.58,
                        "quality_dev": "20/20",
                        "live_128k_verified": False,
                    },
                },
                indent=2,
            )
        )
        return

    if args.output is None:
        parser.error("--output is required unless --plan is set")

    task_dir = Path(__file__).resolve().parents[1]
    env_dir = args.env_dir or (task_dir / "environment")
    args.output.mkdir(parents=True, exist_ok=True)

    _write_json(args.output / "recipe-config.json", recipe_config)
    _write_json(args.output / "probe-chat.json", build_probe_chat())

    for filename in ("inference.job.json", "bench.job.json", "protocol.json"):
        src = env_dir / filename
        if src.is_file():
            data = json.loads(src.read_text(encoding="utf-8"))
            _write_json(args.output / filename, data)

    print(args.output)


if __name__ == "__main__":
    main()
