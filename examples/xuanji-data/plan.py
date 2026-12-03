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
ROWS = 106
MAX_LENGTH = 96 * 1024
MIN_H200_MIB = 130 * 1024


def select_nodeshape(inventory, now):
    observed = datetime.fromisoformat(inventory["observed_at"])
    if observed.tzinfo is None or not -5 <= (now - observed).total_seconds() <= 120:
        raise ValueError("Refresh GPU inventory before planning the Job")
    for count in (4, 8):
        for shape in inventory["shapes"]:
            if (shape["gpu_type"] == "H200" and shape["gpus"] == count and shape["offers"] > 0
                    and shape["min_vram_mib"] >= MIN_H200_MIB):
                return count
    raise ValueError("No suitable single-node H200 offer")


def training_spec(dataset, digest, recipe, runner, model_name, revision, gpus):
    if not re.fullmatch(r"envloop://datasets/[\w.-]+/[\w.-]+@[\w.-]+", dataset):
        raise ValueError("Use a fixed Dataset URI")
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Use the published Dataset manifest digest")
    if not re.fullmatch(r"envloop/train-generic-sft@[a-f0-9]{64}", recipe):
        raise ValueError("Use a pinned Generic SFT Recipe with text tool trace support")
    if not re.fullmatch(r"envloop/bash@[a-f0-9]{40}", runner):
        raise ValueError("Use a pinned Bash Runner")
    if gpus not in (4, 8):
        raise ValueError("Use four or eight H200 GPUs on one node")
    steps_per_epoch = math.ceil(ROWS / gpus)
    return {
        "schema": "envloop.job/v2", "type": "train", "name": "xuanji-data-qwen38-swift-lora",
        "runner": runner, "recipe": recipe, "repeat": 1,
        "resources": {"gpu_type": "H200", "gpus": gpus, "cpus": 32, "memory_mb": 262144,
                      "storage_mb": 307200, "shm_mb": 65536},
        "inputs": {"train_dataset": {"uri": dataset, "manifest_sha256": digest,
                                     "config": "default", "split": "train"}},
        "outputs": {"model": model_name, "revision": revision},
        "params": {
            "trainer": "swift", "swift_model_type": "qwen3_5", "swift_template": "qwen3_8",
            "swift_tool_traces": True, "enable_thinking": False,
            "model": MODEL, "model_revision": MODEL_REVISION, "model_download_transport": "auto",
            "seed": 17, "dtype": "bfloat16", "max_length": MAX_LENGTH,
            "max_steps": EPOCHS * steps_per_epoch, "save_steps": EPOCHS * steps_per_epoch,
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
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
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--output-revision", required=True)
    args = parser.parse_args()
    try:
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        gpus = select_nodeshape(inventory, datetime.now(timezone.utc))
        spec = training_spec(args.dataset, args.manifest_sha256, args.recipe, args.runner,
                             args.output_model, args.output_revision, gpus)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"spec": spec}, indent=2))


if __name__ == "__main__":
    main()
