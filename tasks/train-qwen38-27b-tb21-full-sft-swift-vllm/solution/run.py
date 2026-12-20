"""Planner and live EnvLoop orchestrator for Qwen3.8-27B full-parameter SFT & TB 2.1 RSI loop."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tomllib
from typing import Any

TASK_NAME = "envloop/train-qwen38-27b-tb21-full-sft-swift-vllm"
BLACKLISTED_TOKENS = ("terminal-bench", "terminalbench", "tbench")

TRAIN_SHAPES: dict[str, dict[str, int | str]] = {
    "h200-8": {
        "gpu_type": "H200",
        "gpus": 8,
        "cpus": 64,
        "memory_mb": 524288,
        "storage_mb": 524288,
        "shm_mb": 65536,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
    "h100-8": {
        "gpu_type": "H100",
        "gpus": 8,
        "cpus": 64,
        "memory_mb": 524288,
        "storage_mb": 524288,
        "shm_mb": 65536,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
}


def _env_dir() -> Path:
    configured = os.environ.get("RSI_ENV_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parent.parent / "environment"


def load_assets(env_dir: Path | None = None) -> dict[str, str]:
    root = env_dir or _env_dir()
    raw = tomllib.loads((root / "assets.toml").read_text(encoding="utf-8"))
    assets = raw.get("assets")
    if not isinstance(assets, dict):
        raise ValueError("assets.toml must define an [assets] table")
    return {str(k): str(v) for k, v in assets.items()}


def load_data_recipe(env_dir: Path | None = None) -> dict[str, Any]:
    root = env_dir or _env_dir()
    recipe = tomllib.loads((root / "data-recipe.example.toml").read_text(encoding="utf-8"))
    sources = recipe.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("data-recipe.example.toml must declare at least one source")
    for source in sources:
        repo = str(source.get("hf_dataset") or source.get("local_path") or "").lower()
        if any(token in repo for token in BLACKLISTED_TOKENS):
            raise ValueError(f"Contaminated Terminal-Bench source forbidden: {repo}")
    if int(recipe.get("dedup_ngram", 0)) < 13:
        raise ValueError("dedup_ngram must be >= 13")
    return dict(recipe)


def build_train_profile(
    shape_name: str = "h200-8",
    *,
    max_length: int = 32768,
    max_steps: int = 5,
    learning_rate: float = 1e-5,
    env_dir: Path | None = None,
) -> dict[str, Any]:
    if shape_name not in TRAIN_SHAPES:
        raise ValueError(f"Unsupported train shape: {shape_name}")
    assets = load_assets(env_dir)
    shape = TRAIN_SHAPES[shape_name]
    return {
        "profile": f"tb21-qwen38-27b-full-sft-{shape_name}",
        "recipe": assets["train_recipe"],
        "runner": assets["bash_runner"],
        "train": {
            "resources": {
                "gpu_type": shape["gpu_type"],
                "gpus": shape["gpus"],
                "cpus": shape["cpus"],
                "memory_mb": shape["memory_mb"],
                "storage_mb": shape["storage_mb"],
                "shm_mb": shape["shm_mb"],
            },
            "params": {
                "trainer": "swift",
                "swift_model_type": "qwen3_8",
                "swift_template": "qwen3_8",
                "model": assets["model"],
                "model_revision": assets["model_revision"],
                "method": "sft",
                "dtype": "bfloat16",
                "lora_rank": 0,
                "lora_alpha": 0,
                "target_modules": [],
                "loss_scope": "all_assistant",
                "packing": True,
                "use_liger_kernel": True,
                "freeze_vit": True,
                "gradient_checkpointing": True,
                "enable_thinking": True,
                "max_length": max_length,
                "max_steps": max_steps,
                "learning_rate": learning_rate,
                "warmup_ratio": 0.03,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "lr_scheduler": "cosine",
                "save_steps": 0,
                "per_device_train_batch_size": shape["per_device_train_batch_size"],
                "gradient_accumulation_steps": shape["gradient_accumulation_steps"],
            },
        },
        "outputs": {
            "model": "envloop/qwen38-27b-tb21-full-sft",
            "revision": "iter-01-smoke",
        },
    }


def build_plan(
    *,
    shape_name: str = "h200-8",
    max_cost_usd: float = 3300.0,
    env_dir: Path | None = None,
) -> dict[str, Any]:
    assets = load_assets(env_dir)
    return {
        "task": TASK_NAME,
        "model": assets["model"],
        "model_revision": assets["model_revision"],
        "assets": assets,
        "train_shape": shape_name,
        "eval_inference_shape": {"gpu_type": "H200", "gpus": 2, "tensor_parallel_size": 2},
        "sequential_gpu_release": True,
        "max_cost_usd": max_cost_usd,
        "budget_tiers_usd": {
            "minimal_validation": [580, 750],
            "standard_rsi_light": [1400, 1700],
            "standard_rsi_recommended": [2950, 3300],
            "stretch_rsi": [5300, 5600],
        },
        "milestones": {
            "M0": "5-step 8xH200 full-SFT smoke + 55 GB ANS reload + freeze Base B_0 on TB 2.1",
            "M1": "Phase A 4xH200 LoRA Dev pass rate >= B_0(dev) + 4 pp",
            "M2": "Phase B 8xH200 full-SFT full 89-task k=3 pass rate >= B_0 + 5 pp (95% CI > 0)",
            "M3": "Full 89-task k=5 pass rate >= B_0 + 8-10 pp (early-stop-on-success)",
        },
    }


def resolve_envloop_env(
    env_name: str,
    cli_home: Path,
    *,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from rsi_cookbook.cli import resolve_envloop_env as shared_resolve

    return shared_resolve(
        env_name,
        base_env=base_env,
        cli_home=cli_home,
        require_prod_origin=env_name == "prod",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print validated workflow plan JSON")
    parser.add_argument("--show-data-recipe", action="store_true", help="Print validated Round-1 data_recipe JSON")
    parser.add_argument("--show-train-profile", action="store_true", help="Print validated 8xH200 full-SFT profile JSON")
    parser.add_argument("--train-shape", default="h200-8", choices=sorted(TRAIN_SHAPES))
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float, default=3300.0)
    args = parser.parse_args()

    if args.plan:
        print(json.dumps(build_plan(shape_name=args.train_shape, max_cost_usd=args.max_cost_usd), indent=2))
        return 0
    if args.show_data_recipe:
        print(json.dumps(load_data_recipe(), indent=2))
        return 0
    if args.show_train_profile:
        print(json.dumps(build_train_profile(args.train_shape, max_steps=args.max_steps), indent=2))
        return 0
    parser.error("Specify one of --plan, --show-data-recipe, or --show-train-profile")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
