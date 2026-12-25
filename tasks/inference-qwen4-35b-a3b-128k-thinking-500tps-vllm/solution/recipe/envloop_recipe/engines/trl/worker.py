"""One isolated TRL execution; upstream trainers own the optimization loop."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, cast

from ..checkpoint.resume import commit, provenance, verify
from ..checkpoint.validation import validate_checkpoint
from ..data.vision import VLMRecord, training_row
from ..protocol.phases import TrainingPhase, emit_phase
from ..trainer import gpu_metrics, monitor
from ..trainer.config import TrainingConfig
from ..trl import TRL_VERSION
from ..trl.data import (
    exact_text_reward,
    project_records,
    tokenize_sft,
    tokenize_single_token_rows,
)
from ..trl.model import lora_config, model_type
from ..utils.checks import finite_number
from ..utils.json import read_json


def trainer_options(
    config: TrainingConfig, output: Path, *, evaluate: bool
) -> dict[str, Any]:
    options: dict[str, Any] = dict(
        output_dir=str(output / "native"),
        max_steps=config.max_steps,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        seed=config.seed,
        data_seed=config.seed,
        lr_scheduler_type=config.lr_scheduler,
        warmup_steps=(
            config.warmup_steps
            if config.warmup_steps is not None
            else math.ceil(config.max_steps * config.warmup_ratio)
        ),
        bf16=config.dtype == "bfloat16",
        fp16=config.dtype == "float16",
        logging_strategy="steps",
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="steps",
        save_steps=config.save_steps or config.max_steps,
        save_only_model=False,
        eval_strategy="steps" if evaluate else "no",
        eval_steps=config.max_steps,
        dataloader_num_workers=0,
        optim="adamw_torch",
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
    )
    options.update(monitor.reporting_options())
    if config.gradient_checkpointing:
        options["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if config.method == "sft":
        options.update(
            max_length=config.max_length,
            completion_only_loss=True,
            assistant_only_loss=False,
            packing=False,
            padding_free=False,
        )
        if config.single_token_template is not None:
            options["dataset_kwargs"] = {"skip_prepare_dataset": True}
    else:
        options.update(
            num_generations=2,
            num_generations_eval=2,
            per_device_eval_batch_size=config.per_device_train_batch_size * 2,
            num_iterations=1,
            beta=0.0,
            loss_type="grpo",
            epsilon=0.2,
            scale_rewards="group",
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            use_vllm=False,
            max_completion_length=config.max_length - config.max_length // 2,
        )
        if config.enable_thinking is not None:
            options["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}
    return options


def execute(payload: dict[str, Any]) -> None:
    """The only heavy import boundary. Model snapshots and adapters are local."""
    if importlib.metadata.version("trl") != TRL_VERSION:
        raise ValueError(f"Expected frozen TRL {TRL_VERSION}")
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    trl: Any = importlib.import_module("trl")
    peft: Any = importlib.import_module("peft")
    datasets: Any = importlib.import_module("datasets")
    if torch.cuda.device_count() != 1:
        raise ValueError("TRL execution requires exactly one visible GPU")
    config = TrainingConfig.from_mapping(payload["config"])
    fingerprint = provenance(config, payload["train"], payload["evaluation"],
                             vision=payload.get("vision", False))
    runtime = {name: importlib.metadata.version(name)
               for name in ("torch", "transformers", "trl", "peft", "accelerate")}
    resume = payload.get("resume_from_checkpoint")
    if resume is not None:
        step = verify(Path(resume), config, fingerprint=fingerprint, runtime=runtime)
        if step >= config.max_steps:
            raise ValueError("resume checkpoint has already completed the requested training")
    vision = payload.get("vision", False)
    model_path, output = Path(payload["model"]), Path(payload["output"])
    transformers.set_seed(config.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_config = transformers.AutoConfig.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    processing = tokenizer
    if vision:
        if not hasattr(hf_config, "vision_config"):
            raise ValueError("Image-text SFT requires a vision-language model")
        processing = transformers.AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        if processing.tokenizer.pad_token_id is None:
            processing.tokenizer.pad_token = processing.tokenizer.eos_token
    model = model_type(transformers, hf_config, config).from_pretrained(
        str(model_path),
        dtype=getattr(torch, config.dtype),
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    )
    if config.gradient_checkpointing:
        model.config.use_cache = False
        text_config = getattr(model.config, "text_config", None)
        if text_config is not None:
            text_config.use_cache = False
    if config.lora_rank:
        if payload["adapter"]:
            model = peft.PeftModel.from_pretrained(
                model, payload["adapter"], is_trainable=True
            )
        else:
            model = peft.get_peft_model(
                model,
                lora_config(peft, config),
            )
        model.peft_config["default"].base_model_name_or_path = config.model
        model.peft_config["default"].revision = config.model_revision
    if config.gradient_checkpointing:
        model.enable_input_require_grads()

    def dataset(rows: list[dict[str, Any]] | None) -> Any:
        if rows is None:
            return None
        if vision:
            vision_records = cast("list[VLMRecord]", rows)

            def image_rows(batch: dict[str, list[int]]) -> dict[str, list[Any]]:
                examples = [training_row(vision_records[index]) for index in batch["record_index"]]
                return {
                    key: [example[key] for example in examples]
                    for key in ("images", "prompt", "completion")
                }

            return datasets.Dataset.from_dict(
                {"record_index": list(range(len(rows)))}
            ).with_transform(image_rows)
        template_kwargs: dict[str, bool] = (
            {} if config.enable_thinking is None else {"enable_thinking": config.enable_thinking}
        )
        if config.method == "sft":
            if config.single_token_template is None:
                records = tokenize_sft(rows, tokenizer, config.max_length, **template_kwargs)
            else:
                records = tokenize_single_token_rows(rows, tokenizer, config.max_length)
        else:
            records = project_records(rows, "grpo")
            for record in records:
                tokens = tokenizer.apply_chat_template(
                    record["prompt"],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                    **template_kwargs,
                )
                if len(tokens) > config.max_length // 2:
                    raise ValueError(
                        "GRPO prompt exceeds max_prompt_length; truncation is forbidden"
                    )
        return datasets.Dataset.from_list(records)

    stopped = None

    class Observations(transformers.TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.is_world_process_zero:
                commit(output / "native" / f"checkpoint-{state.global_step}",
                       config, fingerprint, runtime)

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if state.is_world_process_zero:
                if stopped is not None:
                    stopped.set()
                monitor.finish(reset=False)

        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if not state.is_world_process_zero or not logs or "loss" not in logs:
                return
            values = {
                key: float(logs[key])
                for key in ("loss", "grad_norm", "learning_rate", "epoch")
                if key in logs
            }
            for key, value in values.items():
                finite_number(key, value, minimum=float("-inf") if key == "loss" else 0)
            with (output / "native-metrics.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(
                    json.dumps(
                        {"step": state.global_step, "data": values}, allow_nan=False
                    )
                    + "\n"
                )

    common = dict(
        model=model,
        processing_class=processing,
        train_dataset=dataset(payload["train"]),
        eval_dataset=dataset(payload["evaluation"]),
        callbacks=[Observations()],
    )
    options = trainer_options(
        config, output, evaluate=payload["evaluation"] is not None
    )
    if vision:
        collators = importlib.import_module("trl.trainer.sft_trainer")
        collator = collators.DataCollatorForVisionLanguageModeling(
            processor=processing, max_length=None, completion_only_loss=True
        )

        def collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
            batch = collator(examples)
            length = batch["input_ids"].shape[-1]
            if length > config.max_length:
                raise ValueError(f"VLM sample has {length} tokens, exceeding max_length={config.max_length}")
            if "pixel_values" not in batch or not (batch["labels"] != -100).any(dim=-1).all():
                raise ValueError("Expected images and supervised completion tokens")
            return batch

        options["max_length"] = None
        options["dataset_kwargs"] = {"skip_prepare_dataset": True}
        common["data_collator"] = collate
    if config.method == "sft":
        trainer = trl.SFTTrainer(args=trl.SFTConfig(**options), **common)
    else:
        trainer = trl.GRPOTrainer(
            args=trl.GRPOConfig(**options), reward_funcs=exact_text_reward, **common
        )
    if options["report_to"]:
        integrations = importlib.import_module("transformers.integrations")
        callback = trainer.pop_callback(integrations.TrackioCallback)
        if callback is not None:
            trainer.add_callback(callback)
        stopped = gpu_metrics.attach(trainer)
    try:
        emit_phase(TrainingPhase.OPTIMIZER_STARTED)
        if resume is None:
            trainer.train()
        else:
            trainer.train(resume_from_checkpoint=resume)
    finally:
        if stopped is not None:
            stopped.set()
        monitor.finish()
    step = trainer.state.global_step
    if step != config.max_steps:
        raise ValueError("TRL did not complete the requested optimizer steps")
    emit_phase(TrainingPhase.OPTIMIZER_COMPLETED)
    target = output / "checkpoints" / f"checkpoint-{step}"
    emit_phase(TrainingPhase.SAVING)
    trainer.save_model(str(target))
    tokenizer.save_pretrained(str(target))
    if config.lora_rank:
        validate_checkpoint(target, config)
    native = output / "native" / f"checkpoint-{step}"
    verify(native, config, fingerprint=fingerprint, runtime=runtime)
    shutil.copytree(native, output / "checkpoints" / f"training-state-{step}")
    (output / "completion.json").write_text(
        json.dumps(
            dict(
                step=step,
                model=config.model,
                model_revision=config.model_revision,
                trl_version=TRL_VERSION,
                resume_supported=True,
            )
        )
        + "\n"
    )
    emit_phase(TrainingPhase.SAVED)


if __name__ == "__main__":
    execute(read_json(sys.argv[1]))
