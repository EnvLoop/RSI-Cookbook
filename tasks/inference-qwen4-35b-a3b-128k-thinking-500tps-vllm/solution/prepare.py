"""Prepare Qwen4-35B-A3B 128K thinking cold-prefix Roofline-90 deliverables offline."""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm"
MODEL_ID = "Qwen/Qwen4-35B-A3B"
MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
BASE_RECIPE = "envloop/inference-qwen4-35b-a3b-vllm@bbee6eb593a8571e082b5cfced850253f666c07b426c88b655a43330fadffbe4"
CANDIDATE_RECIPE = "rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2"
BENCH_RECIPE = "rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314"
RUNNER = "envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7"
VLLM_IMAGE = (
    "ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-"
    "vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1"
    "@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c"
)
GPU_HOURLY_USD = 7.79
REPLICA_HOURLY_USD = 15.58
ROOFLINE_IDEAL_TPS_PER_GPU_DOLLAR = 198.2064
ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR = 178.3858
ROOFLINE_TARGET_TPS_TOTAL = 2779.2501
ROOFLINE_TARGET_C1_TPS = 1044.3241
ROOFLINE_MAX_TTFT_P95_SEC = 4.2017
ROOFLINE_MAX_COLD_START_SEC = 1200


def build_recipe_config() -> dict[str, Any]:
    """Return the measured 2x H100 TP2 FP8-KV MTP2 Roofline-90 serving config."""
    return {
        "schema": "rsi-cookbook.vllm-serving-config/v2",
        "task": TASK_NAME,
        "base_recipe": BASE_RECIPE,
        "candidate_recipe": "envloop://recipes/" + CANDIDATE_RECIPE,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "model_download_source": "huggingface",
        "prefetch_base_model": True,
        "image": VLLM_IMAGE,
        "gpus": 2,
        "gpu_type": "H100",
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "max_model_len": 131072,
        "max_num_batched_tokens": 131072,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.94,
        "kv_cache_dtype": "fp8",
        "engine_args": {
            "enforce_eager": False,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 131072,
            "quantization": "fp8_per_block",
            "kv_cache_dtype": "fp8",
            "language_model_only": True,
            "gdn_prefill_backend": "flashinfer",
            "moe_backend": "flashinfer_cutlass",
            "linear_backend": "cutlass",
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "disable_log_requests": True,
            "reasoning_parser": "qwen4",
            "tokenizer_mode": "qwen4",
            "trust_remote_code": True,
            "seed": 17,
            "generation_config": "vllm",
            "speculative_config": {
                "method": "mtp",
                "num_speculative_tokens": 2,
                "index_share_for_mtp_iteration": True,
            },
            "engram_config": {
                "cpu_offload": True,
            },
            "attention_config": {
                "indexer_kv_dtype": "fp8",
            },
            "compilation_config": {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
            },
        },
        "extra_engine_flags": [
            "--attention-config {\"indexer_kv_dtype\": \"fp8\"}",
            "--compilation-config {\"mode\": 0, \"cudagraph_mode\": \"FULL_DECODE_ONLY\"}",
        ],
        "job_param_overrides": {
            "max_num_batched_tokens": "recipe default 32768 overridden to 131072 via Inference Job params.max_num_batched_tokens (iteration 2)",
        },
    }


def build_probe_chat() -> dict[str, Any]:
    """Return a deterministic enable_thinking=true cold-prefix smoke chat payload."""
    nonce = secrets.token_hex(16)
    nonce_tail = secrets.token_hex(16)
    prompt = (
        f"{nonce} REQUEST-NONCE {nonce_tail}\n"
        "RECORD category=alpha amount=114\n"
        "RECORD category=beta amount=250\n"
        "RECORD category=alpha amount=486\n"
        "Compute the sum of amount values for category alpha and finish with `FINAL_ANSWER: <integer>`."
    )
    return {
        "model": "YOUR_WORKSPACE_ID/cookbook-qwen4-35b-a3b-128k-roofline90-r8-i2",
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


def build_inference_job() -> dict[str, Any]:
    """Return the validated 2x H100 TP2 inference JobSpec envelope."""
    return {
        "spec": {
            "schema": "envloop.job/v2",
            "type": "inference",
            "name": "cookbook-qwen4-35b-a3b-128k-roofline90-r8-i2",
            "runner": RUNNER,
            "recipe": CANDIDATE_RECIPE,
            "params": {
                "image": VLLM_IMAGE,
                "model_download_source": "huggingface",
                "prefetch_base_model": True,
                "max_model_len": 131072,
                "tensor_parallel_size": 2,
                "data_parallel_size": 1,
                "max_num_batched_tokens": 131072,
                "max_num_seqs": 64,
                "gpu_memory_utilization": 0.94,
                "enforce_eager": False,
                "enable_chunked_prefill": True,
                "enable_prefix_caching": False,
                "async_scheduling": True,
                "kv_cache_dtype": "fp8",
            },
            "resources": {
                "gpus": 2,
                "gpu_type": "H100",
                "cpus": 16,
                "memory_mb": 196608,
                "storage_mb": 262144,
                "shm_mb": 16384,
            },
            "scaling": {
                "min_replicas": 1,
                "max_replicas": 1,
                "scale_to_zero_after_seconds": 300,
            },
            "budget": {
                "max_cost_usd": 10,
            },
        }
    }


def build_bench_job() -> dict[str, Any]:
    """Return the validated frozen Stage 1 fast_probe Bench JobSpec envelope."""
    return {
        "spec": {
            "schema": "envloop.job/v2",
            "type": "bench",
            "name": "cookbook-qwen4-35b-a3b-128k-roofline90-r8-i2-fast",
            "runner": RUNNER,
            "recipe": BENCH_RECIPE,
            "resources": {
                "gpus": 0,
                "cpus": 4,
                "memory_mb": 8192,
                "storage_mb": 20480,
            },
            "params": {
                "endpoint": "/v1/jobs/INFERENCE_JOB_ID/inference",
                "model": "YOUR_WORKSPACE_ID/cookbook-qwen4-35b-a3b-128k-roofline90-r8-i2",
                "stage": "fast_probe",
                "mode": "dev",
            },
            "budget": {
                "max_cost_usd": 2,
            },
        }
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
                    "candidate_recipe": "envloop://recipes/" + CANDIDATE_RECIPE,
                    "hardware_envelope": {"max_gpus": 2, "allowed_gpu_types": ["H100"], "max_replicas": 1},
                    "candidate_hardware": {"gpus": 2, "gpu_type": "H100", "tensor_parallel_size": 2, "data_parallel_size": 1},
                    "context_window": 131072,
                    "thinking": True,
                    "cold_prefix": True,
                    "objective": {
                        "primary_metric": "throughput_per_gpu_dollar",
                        "acceptance": ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR,
                        "acceptance_basis": {
                            "kind": "roofline",
                            "ideal_ceiling": ROOFLINE_IDEAL_TPS_PER_GPU_DOLLAR,
                            "target_ratio": 0.90,
                            "target_tps_total": ROOFLINE_TARGET_TPS_TOTAL,
                            "gpu_hourly_usd": GPU_HOURLY_USD,
                            "replica_hourly_usd": REPLICA_HOURLY_USD,
                        },
                        "secondary_efficiency_metric": "tps_per_gpu",
                    },
                    "hard_gates": {
                        "throughput_per_gpu_dollar_min": ROOFLINE_TARGET_TPS_PER_GPU_DOLLAR,
                        "aggregate_output_tps_c16_min": ROOFLINE_TARGET_TPS_TOTAL,
                        "c16_stability_min_to_mean_ratio": 0.90,
                        "ttft_p95_sec_max": ROOFLINE_MAX_TTFT_P95_SEC,
                        "c1_output_tps_min": ROOFLINE_TARGET_C1_TPS,
                        "quality_dev_min_pass_rate": 0.85,
                        "cold_prefix_zero_cached_tokens": True,
                        "cold_start_ready_sec_max": ROOFLINE_MAX_COLD_START_SEC,
                    },
                    "measured_reference": {
                        "stage": "fast_probe",
                        "aggregate_output_tps_c16_min": 472.96081176006044,
                        "throughput_per_gpu_dollar": 30.35691988190375,
                        "tps_per_gpu": 236.48040588003022,
                        "ttft_p95_sec": 31.209156274795532,
                        "c1_output_tps": None,
                        "cold_start_ready_sec": 533.747318,
                        "quality_dev_pass_rate": 1.0,
                        "gates_passed": False,
                        "gate_failures": [
                            "aggregate_output_tps_c16_min 472.961 < 2779.2501",
                            "ttft_p95_sec 31.209 > 4.2017",
                            "throughput_per_gpu_dollar 30.357 < 178.3858",
                            "c1_output_tps not evaluated in stage1 fast_probe",
                        ],
                        "note": "Best honest 2xH100 TP2 measurement reaches ~17% of the Roofline-90 target; cold 128K prefill dominates wall time.",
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
    _write_json(args.output / "inference.job.json", build_inference_job())
    _write_json(args.output / "bench.job.json", build_bench_job())

    protocol_src = env_dir / "protocol.json"
    if not protocol_src.is_file():
        parser.error(f"Missing protocol template: {protocol_src}")
    _write_json(args.output / "protocol.json", json.loads(protocol_src.read_text(encoding="utf-8")))

    print(args.output)


if __name__ == "__main__":
    main()
