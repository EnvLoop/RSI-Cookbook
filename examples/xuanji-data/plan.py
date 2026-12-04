"""Build a five-epoch Xuanji train request from pinned inputs and live GPU offers."""

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
EPOCHS = 5
DATASETS = {
    "v3": (106, 96 * 1024),
    "v4": (106, 96 * 1024),
    "v5": (27, 32 * 1024),
    "v6": (106, 32 * 1024),
}
LEGACY_GPU_PREFERENCE = (("H200", 4, 130 * 1024), ("H200", 8, 130 * 1024))
GPU_PREFERENCE = (("H100-NVL", 8, 92 * 1024), *LEGACY_GPU_PREFERENCE)


def select_nodeshape(inventory, now, max_length, train_profile=None):
    observed = datetime.fromisoformat(inventory["observed_at"])
    if observed.tzinfo is None or not -5 <= (now - observed).total_seconds() <= 120:
        raise ValueError("Refresh GPU inventory before planning the Job")
    choices = GPU_PREFERENCE if max_length <= 32 * 1024 else LEGACY_GPU_PREFERENCE
    for gpu_type, count, min_vram_mib in choices:
        if train_profile is not None and train_profile != f"{gpu_type}:{count}":
            continue
        for shape in inventory["shapes"]:
            if (shape["gpu_type"] == gpu_type and shape["gpus"] == count and shape["offers"] > 0
                    and shape["min_vram_mib"] >= min_vram_mib):
                return gpu_type, count
    requested = f" for {train_profile}" if train_profile else ""
    raise ValueError(f"No suitable single-node GPU offer{requested} for this Dataset version")


def training_spec(dataset, digest, recipe, runner, model_name, revision, inventory, now, train_profile=None):
    matched = re.fullmatch(r"envloop://datasets/[\w.-]+/xuanji-(?:original|decision_explanations)@(v[3-6])", dataset)
    if matched is None:
        raise ValueError("Use a fixed Xuanji Dataset URI at v3, v4, v5, or v6")
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Use the published Dataset manifest digest")
    if not re.fullmatch(r"envloop/train-generic-sft@[a-f0-9]{64}", recipe):
        raise ValueError("Use a pinned Generic SFT Recipe with text tool trace support")
    if not re.fullmatch(r"envloop/bash@[a-f0-9]{40}", runner):
        raise ValueError("Use a pinned Bash Runner")
    dataset_version = matched[1]
    rows, max_length = DATASETS[dataset_version]
    gpu_type, gpus = select_nodeshape(inventory, now, max_length, train_profile)
    accumulation = 1
    steps_per_epoch = math.ceil(rows / gpus)
    if max_length <= 32 * 1024:
        accumulation = 8 // gpus
        steps_per_epoch = rows // (gpus * accumulation)
    max_steps = EPOCHS * steps_per_epoch
    save_steps = max_steps
    if dataset_version == "v5":
        save_steps = steps_per_epoch
    elif dataset_version == "v6":
        save_steps = 1
    return {
        "schema": "envloop.job/v2", "type": "train", "name": "xuanji-data-qwen38-swift-lora",
        "runner": runner, "recipe": recipe, "repeat": 1,
        "resources": {"gpu_type": gpu_type, "gpus": gpus, "cpus": 32, "memory_mb": 262144,
                      "storage_mb": 307200, "shm_mb": 65536},
        "inputs": {"train_dataset": {"uri": dataset, "manifest_sha256": digest,
                                     "config": "default", "split": "train"}},
        "outputs": {"model": model_name, "revision": revision},
        "params": {
            "trainer": "swift", "swift_model_type": "qwen3_5", "swift_template": "qwen3_8",
            "swift_tool_traces": True, "enable_thinking": False,
            "model": MODEL, "model_revision": MODEL_REVISION, "model_download_transport": "auto",
            "seed": 17, "dtype": "bfloat16", "max_length": max_length,
            "max_steps": max_steps, "save_steps": save_steps,
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": accumulation,
            "gradient_checkpointing": True, "lora_rank": 16, "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"], "learning_rate": 0.00005,
            "lr_scheduler": "cosine", "warmup_ratio": 0.05, "timeout_seconds": 86400,
            "max_retries": 0,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--train-profile", choices=[f"{gpu_type}:{count}" for gpu_type, count, _ in GPU_PREFERENCE],
                        help="Select one GPU profile and check it against fresh inventory")
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--output-revision", required=True)
    args = parser.parse_args()
    try:
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        spec = training_spec(args.dataset, args.manifest_sha256, args.recipe, args.runner,
                             args.output_model, args.output_revision, inventory, datetime.now(timezone.utc),
                             args.train_profile)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"spec": spec}, indent=2))


if __name__ == "__main__":
    main()
