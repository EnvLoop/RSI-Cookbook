from __future__ import annotations

import base64
import importlib
import io
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..checkpoint.validation import validate_checkpoint
from ..protocol.handoff import model_read_token
from ..protocol.results import (
    CheckpointCandidate,
    TrainingResult,
    write_failure,
    write_results,
)
from ..trainer.config import TrainingConfig
from ..trl.model import resolve_model
from ..utils.fs import safe_path, safe_tree
from .main import publish_saved
from .provision import prepared_python, provision


def training_row(record: dict[str, str]) -> dict[str, Any]:
    image_module = importlib.import_module("PIL.Image")
    raw = base64.b64decode(record["image_base64"], validate=True)
    with image_module.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as source:
        if source.width * source.height > 16_000_000:
            raise ValueError("Training image exceeds pixel limit")
        image = source.convert("RGB")
    return {
        "images": [image],
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": record["prompt"]},
                ],
            }
        ],
        "completion": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": record["completion"]},
                ],
            }
        ],
    }


def read_records(path: Path) -> list[dict[str, str]]:
    rows = []
    with safe_path(path / "records.jsonl").open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or set(row) != {"image_base64", "prompt", "completion"}
                or any(
                    not isinstance(value, str) or not value.strip()
                    for value in row.values()
                )
            ):
                raise ValueError("Expected image_base64, prompt and completion strings")
            rows.append(row)
    if not rows:
        raise ValueError("VLM SFT requires at least one training record")
    return rows


def run(
    rows: list[dict[str, str]],
    config: TrainingConfig,
    stop_on_loss_decrease: bool,
    output: Path,
    *,
    hf_token: str | None = None,
) -> None:
    if stop_on_loss_decrease and (len(rows) != 1 or config.max_steps < 2):
        raise ValueError(
            "Comparable per-step loss requires a single training record and at least two steps"
        )
    prepared_python()
    torch: Any = importlib.import_module("torch")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One BF16-capable CUDA GPU is required")
    transformers: Any = importlib.import_module("transformers")
    trl: Any = importlib.import_module("trl")
    peft: Any = importlib.import_module("peft")
    datasets: Any = importlib.import_module("datasets")
    collators: Any = importlib.import_module("trl.trainer.sft_trainer")
    transformers.set_seed(config.seed)

    losses: list[float] = []
    with (output / "loss.jsonl").open("x"):
        pass

    class StopAfterDecrease(transformers.TrainerCallback):
        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if not logs or "loss" not in logs:
                return
            loss = float(logs["loss"])
            if not math.isfinite(loss):
                raise ValueError("Non-finite VLM training loss")
            with (output / "loss.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({"step": state.global_step, "loss": loss}) + "\n"
                )
            losses.append(loss)
            if stop_on_loss_decrease and loss < losses[0]:
                control.should_training_stop = True

    with tempfile.TemporaryDirectory(prefix="envloop-vlm-sft-") as private:
        snapshot = str(resolve_model(config, Path(private), hf_token=hf_token))
        processor = transformers.AutoProcessor.from_pretrained(
            snapshot,
            trust_remote_code=False,
            local_files_only=True,
        )
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        collator = collators.DataCollatorForVisionLanguageModeling(
            processor=processor,
            max_length=None,
            completion_only_loss=True,
        )

        def collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
            batch = collator(examples)
            if (
                "pixel_values" not in batch
                or batch["input_ids"].shape[-1] > config.max_length
                or not (batch["labels"] != -100).any(dim=-1).all()
            ):
                raise ValueError(
                    "Expected a bounded image batch with supervised completion tokens"
                )
            return batch

        collate([training_row(rows[0])])
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            snapshot,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
            local_files_only=True,
        )
        model.config.use_cache = False
        adapter = peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules=list(config.target_modules),
        )

        def vision_rows(batch: dict[str, list[str]]) -> dict[str, list[Any]]:
            examples = [
                training_row(dict(zip(batch, values, strict=True)))
                for values in zip(*batch.values(), strict=True)
            ]
            return {
                key: [example[key] for example in examples]
                for key in ("images", "prompt", "completion")
            }

        options = trl.SFTConfig(
            output_dir=str(Path(private) / "trainer"),
            max_steps=config.max_steps,
            seed=config.seed,
            learning_rate=config.learning_rate,
            lr_scheduler_type="constant",
            bf16=True,
            per_device_train_batch_size=1,
            max_length=None,
            completion_only_loss=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            packing=False,
            save_strategy="no",
            report_to=[],
            logging_steps=1,
            remove_unused_columns=False,
            logging_nan_inf_filter=False,
        )
        trainer = trl.SFTTrainer(
            model=model,
            args=options,
            processing_class=processor,
            data_collator=collate,
            train_dataset=datasets.Dataset.from_list(rows).with_transform(vision_rows),
            peft_config=adapter,
            callbacks=[StopAfterDecrease()],
        )
        trainer.model.peft_config["default"].base_model_name_or_path = config.model
        trainer.model.peft_config["default"].revision = config.model_revision
        trainer.train()
        if not losses:
            raise RuntimeError("Trainer produced no loss observations")
        if stop_on_loss_decrease and (len(losses) < 2 or losses[-1] >= losses[0]):
            raise RuntimeError("Training loss did not decrease within the step limit")
        trainer.save_model(str(Path(private) / "adapter"))
        step = trainer.state.global_step
        checkpoint = output / "checkpoints" / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(Path(private) / "adapter" / name, checkpoint / name)
    validate_checkpoint(checkpoint, config)
    write_results(
        output,
        TrainingResult(
            steps_completed=step,
            final_loss=losses[-1],
            checkpoints=(CheckpointCandidate(checkpoint, "adapter", step),),
            metrics={"initial_loss": losses[0]},
            model=config.model,
            model_revision=config.model_revision,
        ),
        defer_success=True,
    )


def main() -> None:
    params = json.loads(safe_path(os.environ["ENVLOOP_PARAMS_FILE"]).read_text())
    slots = json.loads(safe_path(os.environ["ENVLOOP_INPUTS_FILE"]).read_text())
    output = safe_tree(os.environ["ENVLOOP_OUTPUT_DIR"])
    dataset = safe_tree(slots["train_dataset"]["path"])
    config = TrainingConfig.from_mapping(
        {
            key: params[key]
            for key in (
                "model",
                "model_revision",
                "max_steps",
                "max_length",
                "learning_rate",
                "lora_rank",
                "lora_alpha",
                "target_modules",
            )
        }
    )
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", config.model)
        or config.lora_rank == 0
    ):
        raise ValueError("A public HF repository and positive LoRA rank are required")
    stop_on_loss_decrease = params["stop_on_loss_decrease"]
    if type(stop_on_loss_decrease) is not bool:
        raise ValueError("stop_on_loss_decrease must be a boolean")
    ambient = dict(os.environ)
    root = safe_tree(ambient["ENVLOOP_RECIPE_ROOT"])
    try:
        run(read_records(dataset), config, stop_on_loss_decrease, output, hf_token=model_read_token(params))
        with tempfile.TemporaryDirectory(
            prefix="envloop-vlm-publication-"
        ) as directory:
            private = Path(directory).resolve()
            environment: dict[str, str] = {}
            provision(root, private, environment)
            publish_saved(root, private, environment, ambient, output)
    except BaseException:
        write_failure(output)
        raise


if __name__ == "__main__":
    main()
