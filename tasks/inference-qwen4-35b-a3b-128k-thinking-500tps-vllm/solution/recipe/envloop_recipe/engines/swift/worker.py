"""Run native Swift SFT and export its observed steps and portable LoRA weights."""

from __future__ import annotations

import base64
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from ..checkpoint.live import CHECKPOINT_QUEUE, publish_step
from ..checkpoint.validation import validate_checkpoint, validate_full_model_checkpoint
from ..data.vision import VLMRecord, training_row
from ..protocol.phases import TrainingPhase, emit_phase
from ..trainer import gpu_metrics, monitor
from ..trainer.config import TrainingConfig
from ..trl.outputs import read_observations
from ..utils.fs import safe_path, safe_tree
from ..utils.json import read_json
from . import installed_version
from .qwen_tool_sft import configure_template, prepare_bundles
from .step_trace import StepTrace


def arguments(
    config: TrainingConfig, model: Path, work: Path, *, evaluation: bool, report_to: str = "none",
    fsdp_config: Path | None = None, text_bundle: bool = False,
    eval_after_save: bool = False,
) -> list[str]:
    if (
        config.trainer != "swift"
        or config.swift_model_type is None
        or config.swift_template is None
        or isinstance(config.target_modules, str)
    ):
        raise ValueError("Expected a Swift SFT configuration")
    if eval_after_save and (not evaluation or config.swift_eval_steps):
        raise ValueError("Final Swift evaluation requires a separate validation dataset and no periodic evaluation")
    args = [
        "--model",
        str(model),
        "--model_type",
        config.swift_model_type,
        "--template",
        config.swift_template,
        "--use_hf",
        "true",
        "--dataset",
        str(work / "train.jsonl"),
        "--strict",
        "true",
        "--split_dataset_ratio",
        "0",
        "--loss_scale",
        "default" if config.loss_scope == "all_assistant" else "last_round",
        "--max_length",
        str(config.max_length),
        "--truncation_strategy",
        "delete",
        "--packing",
        str(config.packing).lower(),
        "--tuner_type",
        "lora" if config.lora_rank else "full",
    ]
    if config.lora_rank:
        args.extend(
            [
                "--lora_rank",
                str(config.lora_rank),
                "--lora_alpha",
                str(int(config.lora_alpha)),
                "--lora_dropout",
                str(config.lora_dropout),
                "--target_modules",
                *config.target_modules,
            ]
        )
    args.extend(
        [
            "--max_steps",
            str(config.max_steps),
            "--seed",
            str(config.seed),
            "--per_device_train_batch_size",
            str(config.per_device_train_batch_size),
            "--gradient_accumulation_steps",
            str(config.gradient_accumulation_steps),
            "--gradient_checkpointing",
            str(config.gradient_checkpointing and fsdp_config is None).lower(),
            "--learning_rate",
            str(config.learning_rate),
            "--lr_scheduler_type",
            config.lr_scheduler,
            "--warmup_steps",
            str(
                config.warmup_steps
                if config.warmup_steps is not None
                else int(config.max_steps * config.warmup_ratio)
            ),
            "--torch_dtype",
            config.dtype,
            "--logging_steps",
            "1",
            "--report_to",
            report_to,
            "--output_dir",
            str(work / "native"),
            "--add_version",
            "false",
            "--save_strategy",
            "steps",
            "--save_steps",
            str(config.save_steps or config.max_steps),
            "--save_total_limit",
            "4" if config.swift_eval_steps else "1",
            "--save_only_model",
            "true",
            "--eval_strategy",
            "steps" if evaluation and not eval_after_save else "no",
        ]
    )
    if config.weight_decay > 0:
        args.extend(["--weight_decay", str(config.weight_decay)])
    if config.max_grad_norm is not None:
        args.extend(["--max_grad_norm", str(config.max_grad_norm)])
    if config.use_liger_kernel:
        args.extend(["--use_liger_kernel", "true"])
    if evaluation:
        args.extend(["--val_dataset", str(work / "eval.jsonl")])
        if eval_after_save:
            args.extend(["--per_device_eval_batch_size", "1", "--load_best_model_at_end", "false"])
        else:
            args.extend(["--eval_steps", str(config.swift_eval_steps or config.max_steps)])
    if config.swift_eval_steps:
        if not evaluation:
            raise ValueError("swift_eval_steps requires a validation dataset")
        args.extend(["--metric_for_best_model", "eval_loss", "--greater_is_better", "false"])
    if (
        (config.swift_template == "qwen3_8" and (config.swift_tool_traces or config.enable_thinking is not None))
        or config.swift_template == "qwen4_moe"
    ):
        args.extend(["--enable_thinking", str(config.enable_thinking is True).lower()])
    if config.swift_model_type == "qwen4_moe":
        args.extend(["--freeze_vit", "true", "--freeze_aligner", "true", "--attn_impl", "sdpa"])
    elif config.freeze_vit:
        args.extend(["--freeze_vit", "true", "--freeze_aligner", "true"])
    if text_bundle or config.swift_logits_to_keep:
        args.extend(["--use_logits_to_keep", "true"])
    if config.swift_dataloader_workers is not None:
        args.extend(["--dataloader_num_workers", str(config.swift_dataloader_workers)])
    if config.swift_attention is not None:
        args.extend(["--attn_impl", config.swift_attention])
    if fsdp_config is not None:
        args.extend(["--fsdp", str(fsdp_config)])
    return args


def swift_vision_row(record: VLMRecord, directory: Path) -> dict[str, Any]:
    directory.mkdir()
    paths = []
    for index, image in enumerate(training_row(record)["images"]):
        path = directory / f"{index}.png"
        image.save(path)
        paths.append(str(path))
    messages = []
    for message in record["prompt"] + record["completion"]:
        parts = []
        for block in message["content"]:
            if block["type"] == "image":
                parts.append("<image>")
            else:
                text = block["text"]
                if any(tag in text for tag in ("<image>", "<video>", "<audio>", "<start-image>")):
                    raise ValueError("Swift media markers must be supplied as image placeholders")
                parts.append(text)
        messages.append({"role": message["role"], "content": "".join(parts)})
    return {"messages": messages, "images": paths}


def swift_trace_row(row: dict[str, Any], images: dict[str, str]) -> dict[str, Any]:
    messages = [
        {**message, "loss": index == len(row["messages"]) - 1}
        if message["role"] == "assistant" else message
        for index, message in enumerate(row["messages"])
    ]
    result = {"messages": messages, "tools": row["tools"], "images": [images[ref] for ref in row["images"]]}
    if "loss_tokens" in row:
        result["channel"] = f"envloop-loss-tokens:{row['loss_tokens']}"
    return result


def checked_encoding(encode: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    def encode_and_check(row: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        encoded = encode(row, *args, **kwargs)
        channel = row.get("channel") if isinstance(row, dict) else None
        if isinstance(channel, str) and channel.startswith("envloop-loss-tokens:"):
            expected = int(channel.removeprefix("envloop-loss-tokens:"))
            labels, ids = encoded.get("labels"), encoded.get("input_ids")
            if (not isinstance(labels, list) or not isinstance(ids, list) or len(labels) != len(ids)
                    or not 0 < expected < len(labels) or any(label != -100 for label in labels[:-expected])
                    or labels[-expected:] != ids[-expected:]):
                raise ValueError(f"Qwen processor labels differ from the expected {expected}-token assistant suffix")
            encoded.pop("channel", None)
        return encoded

    return encode_and_check


def export(
    config: TrainingConfig, model: Path, native: Path, output: Path, state: Any,
    *, swift_version: str, final_evaluation: Mapping[str, int | float] | None = None,
) -> None:
    step = config.max_steps
    expected = native / f"checkpoint-{step}"
    if (
        not isinstance(state, dict)
        or type(state.get("global_step")) is not int
        or state["global_step"] != step
        or state.get("last_model_checkpoint") != str(expected)
        or not isinstance(state.get("log_history"), list)
    ):
        raise ValueError(
            "Swift did not report the requested optimizer step and final save"
        )
    records = []
    validation: dict[int, float] = {}
    for row in state["log_history"]:
        if not isinstance(row, dict):
            raise ValueError("Malformed Swift log history")
        if "loss" in row:
            records.append(
                json.dumps({"step": row.get("step"), "data": row}, allow_nan=False)
            )
        if config.swift_eval_steps and "eval_loss" in row:
            evaluated, loss = row.get("step"), row["eval_loss"]
            if (type(evaluated) is not int or evaluated in validation
                    or type(loss) not in (int, float) or not math.isfinite(loss)):
                raise ValueError("Malformed Swift validation observation")
            validation[evaluated] = loss
    metrics = output / "native-metrics.jsonl"
    metrics.write_text("\n".join(records) + "\n", encoding="utf-8")
    if max(read_observations(metrics)) != step:
        raise ValueError("Swift optimizer observations do not reach the final save")
    receipt: dict[str, Any] = {
        "swift_version": swift_version, "step": step,
        "model": config.model, "model_revision": config.model_revision,
    }
    if final_evaluation is not None:
        if final_evaluation.get("step") != step:
            raise ValueError("Missing Swift evaluation after final checkpoint publication")
        receipt["final_evaluation"] = dict(final_evaluation)
    saved_steps = {step}
    if config.swift_eval_steps:
        if sorted(validation) != list(range(config.swift_eval_steps, step + 1, config.swift_eval_steps)):
            raise ValueError("Missing Swift validation observations")
        best = min(validation, key=lambda evaluated: (validation[evaluated], evaluated))
        if state.get("best_model_checkpoint") != str(native / f"checkpoint-{best}"):
            raise ValueError("Swift best checkpoint differs from the observed validation losses")
        saved_steps = set(range(max(1, step - 2), step + 1)) | {best}
        receipt.update(best_step=best, retained_steps=sorted(saved_steps), validation_loss=validation)
    for saved_step in sorted(saved_steps):
        if config.lora_rank:
            export_adapter(config, model, native / f"checkpoint-{saved_step}", output)
        else:
            export_full_model(config, native / f"checkpoint-{saved_step}", output)
    (output / "completion.json").write_text(json.dumps(receipt, allow_nan=False) + "\n", encoding="utf-8")


_PORTABLE_MODEL_FILES = frozenset({
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
})


def export_full_model(config: TrainingConfig, expected: Path, output: Path) -> None:
    saved = safe_tree(expected)
    if (saved / "adapter_config.json").exists():
        raise ValueError("Full-parameter export encountered unexpected adapter_config.json")
    target = output / "checkpoints" / expected.name
    target.mkdir(parents=True)
    for entry in sorted(saved.iterdir()):
        if not entry.is_file() or entry.is_symlink():
            continue
        if entry.name.endswith(".safetensors") or entry.name in _PORTABLE_MODEL_FILES:
            shutil.copyfile(safe_path(entry), target / entry.name)
    validate_full_model_checkpoint(target, config)


def export_adapter(config: TrainingConfig, model: Path, expected: Path, output: Path) -> None:
    saved = safe_tree(expected)
    adapter = read_json(saved / "adapter_config.json")
    if not isinstance(adapter, dict) or adapter.get("base_model_name_or_path") != str(
        model
    ):
        raise ValueError("Swift did not save an adapter for the materialized model")
    if adapter.get("modules_to_save") == []:
        adapter["modules_to_save"] = None
    adapter.update(base_model_name_or_path=config.model, revision=config.model_revision)
    target = output / "checkpoints" / expected.name
    target.mkdir(parents=True)
    (target / "adapter_config.json").write_text(
        json.dumps(adapter, allow_nan=False) + "\n", encoding="utf-8"
    )
    shutil.copyfile(
        safe_path(saved / "adapter_model.safetensors"),
        target / "adapter_model.safetensors",
    )


def attach_step_publisher(
    pipeline: Any, queue: Path, config: TrainingConfig, model: Path, work: Path,
    *, distributed: bool, topology: Mapping[str, tuple[int, ...]] | None,
    trace: StepTrace | None = None,
    final_evaluation: dict[str, int | float] | None = None,
) -> None:
    callback_base = importlib.import_module("transformers").TrainerCallback
    train = pipeline.train

    class PublishOnSave(callback_base):
        def __init__(self, trainer: Any, evaluation_rows: int) -> None:
            self.trainer = trainer
            self.evaluation_rows = evaluation_rows

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            step = state.global_step
            if state.is_world_process_zero:
                publication_start_ns = time.monotonic_ns() if trace is not None else 0

                def stage(staged: Path) -> None:
                    name = f"checkpoint-{step}"
                    if config.lora_rank:
                        export_adapter(config, model, work / "native" / name, staged)
                        validate_checkpoint(staged / "checkpoints" / name, config, expected_tensors=topology)
                    else:
                        export_full_model(config, work / "native" / name, staged)

                publish_step(queue, step, config, stage)
                if trace is not None:
                    trace.publication_ack(step, publication_start_ns)
            if distributed:
                importlib.import_module("torch.distributed").barrier()
            if final_evaluation is not None and step == config.max_steps:
                if final_evaluation:
                    raise ValueError("Swift reported duplicate final evaluation")
                started = time.monotonic_ns()
                loss = self.trainer.evaluate().get("eval_loss")
                if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
                    raise ValueError("Swift did not report a finite final evaluation loss")
                final_evaluation.update(step=step, loss=loss, examples=self.evaluation_rows,
                                        elapsed_ns=time.monotonic_ns() - started)

    def train_with_publisher(trainer: Any) -> Any:
        evaluation_rows = 0
        if final_evaluation is not None:
            with (work / "eval.jsonl").open("rb") as records:
                evaluation_rows = sum(1 for line in records if line.strip())
            if not evaluation_rows or trainer.eval_dataset is None or len(trainer.eval_dataset) != evaluation_rows:
                raise ValueError("Swift validation rows differ from the prepared dataset")
        trainer.add_callback(PublishOnSave(trainer, evaluation_rows))
        return train(trainer)

    pipeline.train = train_with_publisher


def main(payload: Path, *, distributed_rank: bool = False) -> None:
    request = read_json(payload)
    config = TrainingConfig.from_mapping(request["config"])
    model, output, work = (
        Path(request["model"]),
        Path(request["output"]),
        payload.parent,
    )
    gpus = request.get("gpus", 1)
    if distributed_rank:
        if gpus <= 1 or int(os.environ["LOCAL_WORLD_SIZE"]) != gpus or int(os.environ["WORLD_SIZE"]) != gpus:
            raise ValueError("Swift distributed execution requires all ranks on one node")
    else:
        prepare_inputs(request, config, model, work)
        if gpus > 1:
            fsdp_config = {
                "fsdp": "full_shard auto_wrap",
                "fsdp_config": {
                    "fsdp_version": 2,
                    "reshard_after_forward": True,
                    "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                    "cpu_ram_efficient_loading": True,
                    "state_dict_type": "FULL_STATE_DICT",
                    "activation_checkpointing": config.gradient_checkpointing,
                },
            }
            (work / "fsdp.json").write_text(json.dumps(fsdp_config), encoding="utf-8")
            subprocess.run([
                sys.executable, "-P", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc-per-node={gpus}", "--module", "envloop_recipe.engines.swift.worker",
                str(payload), "--distributed-worker",
            ], check=True)
            return
    trace_bundles = request.get("trace_bundles") or {}
    topology = request.get("checkpoint_topology")
    text_bundle = bool(trace_bundles) and not any(Path(trace_bundles["train"]).parent.glob("*.tar"))
    run_native(config, model, work, output, evaluation=request["evaluation"] is not None or "eval" in trace_bundles,
               fsdp_config=work / "fsdp.json" if distributed_rank else None,
               write_rank=not distributed_rank or int(os.environ["RANK"]) == 0,
               qwen_bundle=bool(trace_bundles), text_bundle=text_bundle,
               step_trace=request.get("swift_step_trace", False),
               eval_after_save=request.get("swift_eval_after_save", False),
               topology={name: tuple(shape) for name, shape in topology.items()} if topology is not None else None)


def prepare_inputs(request: dict[str, Any], config: TrainingConfig, model: Path, work: Path) -> None:
    for name in ("config.json", "tokenizer_config.json", "processor_config.json"):
        metadata = model / name
        if metadata.is_file() and read_json(metadata).get("auto_map") and not config.trust_remote_code:
            raise ValueError(f"Swift does not support custom model code in {name}")
    trace_bundles = request.get("trace_bundles")
    if trace_bundles:
        counts = prepare_bundles(trace_bundles, model, work, max_length=config.max_length)
        batch = (request.get("gpus", 1) * config.per_device_train_batch_size * config.gradient_accumulation_steps)
        if counts["train"] < batch:
            raise ValueError("Training data must contain a complete global batch")
        return
    trace_paths: dict[str, str] = {}
    if config.swift_tool_traces:
        media = work / "trace-images"
        media.mkdir()
        for digest, encoded in request["trace_images"].items():
            path = media / f"{digest}.png"
            path.write_bytes(base64.b64decode(encoded, validate=True))
            trace_paths[digest] = str(path)
    for name, records in (("train", request["train"]), ("eval", request["evaluation"])):
        if records is not None:
            with (work / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                for index, row in enumerate(records):
                    if config.swift_tool_traces:
                        projected = swift_trace_row(row, trace_paths)
                    elif request.get("vision", False):
                        projected = swift_vision_row(row, work / f"{name}-images-{index}")
                    else:
                        projected = {"messages": row["messages"]}
                        if "tools" in row:
                            projected["tools"] = row["tools"]
                    stream.write(json.dumps(projected, ensure_ascii=False) + "\n")


def run_native(
    config: TrainingConfig, model: Path, work: Path, output: Path, *, evaluation: bool,
    fsdp_config: Path | None, write_rank: bool, qwen_bundle: bool = False, text_bundle: bool = False,
    topology: Mapping[str, tuple[int, ...]] | None = None,
    step_trace: bool = False,
    eval_after_save: bool = False,
) -> None:
    if eval_after_save and (not qwen_bundle or text_bundle or CHECKPOINT_QUEUE not in os.environ):
        raise ValueError("Final Swift evaluation requires a native image bundle and the live checkpoint publisher")
    final_evaluation: dict[str, int | float] | None = {} if eval_after_save else None
    swift_version = installed_version()
    if config.swift_model_type == "qwen4_moe":
        os.environ["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "1"
    configure_image_pixels(config, model)
    monitor.activate_site()
    ray_spec = find_spec("ray")
    if ray_spec is not None and ray_spec.origin is None and ray_spec.submodule_search_locations is not None:
        cast("dict[str, ModuleType | None]", sys.modules)["ray"] = None
    swift = importlib.import_module("swift.pipelines.train.sft")
    options = monitor.reporting_options()
    if write_rank:
        emit_phase(TrainingPhase.OPTIMIZER_STARTED)
    try:
        pipeline = swift.SwiftSft(arguments(
            config, model, work, evaluation=evaluation, fsdp_config=fsdp_config, text_bundle=text_bundle,
            report_to="trackio" if options["report_to"] else "none",
            eval_after_save=eval_after_save,
        ))
        if qwen_bundle:
            configure_template(pipeline.template)
        elif config.swift_tool_traces and config.swift_template == "qwen3_8":
            pipeline.template.encode = checked_encoding(pipeline.template.encode)
        trace = None
        if step_trace:
            if CHECKPOINT_QUEUE not in os.environ or (
                config.swift_template == "qwen3_8" and (not qwen_bundle or text_bundle)
            ):
                raise ValueError("Swift step trace requires unpacked causal inputs and the live checkpoint publisher")
            trace = StepTrace(work, distributed=fsdp_config is not None)
            native_train = pipeline.train

            def train_with_trace(trainer: Any) -> Any:
                trace.attach(trainer)
                return native_train(trainer)

            pipeline.train = train_with_trace
        if CHECKPOINT_QUEUE in os.environ:
            attach_step_publisher(
                pipeline, Path(os.environ[CHECKPOINT_QUEUE]), config, model, work,
                distributed=fsdp_config is not None, topology=topology, trace=trace, final_evaluation=final_evaluation,
            )
        if options["report_to"]:
            training_args = pipeline.args.training_args
            training_args.trackio_space_id = options["trackio_space_id"]
            training_args.trackio_bucket_id = options["trackio_bucket_id"]
            training_args.trackio_static_space_id = options["trackio_static_space_id"]
            if write_rank:
                train = pipeline.train

                def train_with_gpu_metrics(trainer: Any) -> Any:
                    stopped = gpu_metrics.attach(trainer)
                    try:
                        return train(trainer)
                    finally:
                        stopped.set()

                pipeline.train = train_with_gpu_metrics
        state = pipeline.main()
    finally:
        if write_rank:
            monitor.finish()
    if write_rank:
        export(config, model, work / "native", output, state, swift_version=swift_version,
               final_evaluation=final_evaluation)
        emit_phase(TrainingPhase.SAVED)


def configure_image_pixels(config: TrainingConfig, model: Path) -> None:
    if config.min_pixels is None or config.max_pixels is None:
        return
    vision = read_json(model / "config.json").get("vision_config", {})
    if not isinstance(vision, dict):
        raise ValueError("Image pixel bounds require the model's vision_config")
    patch_size = vision.get("patch_size")
    merge_size = vision.get("spatial_merge_size")
    if type(patch_size) is not int or patch_size < 1 or type(merge_size) is not int or merge_size < 1:
        raise ValueError("Vision patch_size and spatial_merge_size must be positive integers")
    pixels_per_token = (patch_size * merge_size) ** 2
    if config.min_pixels % pixels_per_token or config.max_pixels % pixels_per_token:
        raise ValueError(f"min_pixels and max_pixels must be multiples of {pixels_per_token} for this model")
    os.environ.update(
        MIN_PIXELS=str(config.min_pixels), MAX_PIXELS=str(config.max_pixels),
        SPATIAL_MERGE_SIZE=str(merge_size),
        IMAGE_MIN_TOKEN_NUM=str(config.min_pixels // pixels_per_token),
        IMAGE_MAX_TOKEN_NUM=str(config.max_pixels // pixels_per_token),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), distributed_rank=sys.argv[2:] == ["--distributed-worker"])
