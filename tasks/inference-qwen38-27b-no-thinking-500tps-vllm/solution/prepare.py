"""Prepare offline Qwen3.8-27B no-thinking serving deliverables without contacting EnvLoop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen38-27b-no-thinking-500tps-vllm"
MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
BASE_RECIPE = "envloop/inference-qwen38-27b-vllm@7742edd7574f26d5fe8bac2d9c4108d0d01be63ba481c39c883c570b6e40ae9c"


def build_recipe_config() -> dict[str, Any]:
    """Return the verified 1x H100 no-thinking vLLM Recipe configuration (684.88 TPS)."""
    return {
        "schema": "rsi-cookbook.vllm-serving-config/v1",
        "task": TASK_NAME,
        "base_recipe": BASE_RECIPE,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "max_model_len": 4096,
        "max_num_batched_tokens": 16384,
        "gpu_memory_utilization": 0.94,
        "download_env": {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_XET_NUM_CONCURRENT_RANGE_GETS": "32",
        },
        "engine_args": {
            "enforce_eager": False,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 16384,
            "quantization": "fp8",
            "kv_cache_dtype": "fp8",
            "language_model_only": True,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "disable_log_requests": True,
            "seed": 17,
            "generation_config": "vllm",
            "speculative_config": {
                "method": "mtp",
                "num_speculative_tokens": 1,
            },
        },
    }


def build_probe_chat() -> dict[str, Any]:
    """Return a deterministic enable_thinking=false smoke chat payload."""
    return {
        "model": "YOUR_WORKSPACE_ID/cookbook-qwen38-no-thinking-500tps",
        "temperature": 0,
        "seed": 17,
        "max_tokens": 64,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
        "messages": [
            {
                "role": "user",
                "content": "Compute 17 * 23 and answer with only the integer.",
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
                    "hardware": {"gpus": 1, "gpu_type": "H100", "replicas": 1},
                    "thinking": False,
                    "target_tps_c16": 500.0,
                    "reference_best_tps_c16": 684.88,
                    "reference_quality_dev": "14/20",
                    "key_optimizations": [
                        "enforce_eager=false (CUDA Graphs)",
                        "max_num_seqs=64, max_num_batched_tokens=16384",
                        "quantization=fp8 + kv_cache_dtype=fp8",
                        "language_model_only=true",
                        "speculative_config={method: mtp, num_speculative_tokens: 1}",
                        "HF_XET_HIGH_PERFORMANCE=1",
                    ],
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
