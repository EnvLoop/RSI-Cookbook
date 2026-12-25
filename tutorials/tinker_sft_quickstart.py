"""Run the EnvLoop Tinker-compatible Supervised Fine-Tuning (SFT) Quickstart (Pig Latin LoRA).

Demonstrates EnvLoop's Tinker-compatible interactive LoRA SFT workflow through
the public EnvLoop Python SDK (``from envloop import Client`` and
``from envloop.tinker import types``) across either the self-hosted
``envloop_tinker`` backend or the external Tinker-compatible passthrough
``native_tinker`` backend:

1. Open a managed interactive Train Job via ``client.tinker.service_client(...)``.
2. Discover supported models with ``get_server_capabilities()`` and create a LoRA
   training client with ``create_lora_training_client(...)``.
3. Convert English -> Pig Latin examples into shifted next-token ``types.Datum``
   records (prompt weights ``0.0``, completion weights ``1.0``).
4. Run ``forward_backward(..., "cross_entropy")`` and ``optim_step(AdamParams(...))``,
   verifying each step produces a finite scalar loss.
5. Snapshot weights with ``save_weights_for_sampler(...)`` and sample the fine-tuned
   adapter on ``"English: coffee break\\nPig Latin:"``.
6. Close cleanly via context manager and verify terminal Job status plus
   ``cleanup_confirmed=True``.

Install the optional training extra for live runs:
``pip install "envloop-cli[train]"``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

BACKENDS: tuple[str, ...] = ("native_tinker", "envloop_tinker")
DEFAULT_PROMPT = "English: coffee break\nPig Latin:"

TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"completed", "succeeded", "failed", "cancelled"}
)
EXPECTED_STOPPED_STATUSES: frozenset[str] = frozenset(
    {"completed", "succeeded", "cancelled"}
)

# Pig Latin LoRA SFT quickstart examples (English -> Pig Latin).
EXAMPLES: tuple[dict[str, str], ...] = (
    {"input": "banana split", "output": "anana-bay plit-say"},
    {"input": "quantum physics", "output": "uantum-qay hysics-pay"},
    {"input": "donut shop", "output": "onut-day hop-say"},
    {"input": "pickle jar", "output": "ickle-pay ar-jay"},
    {"input": "space exploration", "output": "pace-say exploration-way"},
    {"input": "rubber duck", "output": "ubber-ray uck-day"},
)

# Prefer small, ungated HF models so get_tokenizer() works without gated HF tokens.
PREFERRED_NATIVE_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
)

PREFERRED_ENVLOOP_MODELS: tuple[str, ...] = (
    "envloop/tiny-gpt2",
    "envloop/tiny-qwen",
)

TINY_BUILTIN_MODELS: frozenset[str] = frozenset(
    {"envloop/tiny-gpt2", "envloop/tiny-qwen", "tiny://gpt2", "tiny://qwen"}
)


class _ByteLevelTokenizer:
    """Byte-level tokenizer (vocab 256, bos=0, eos=1) for offline tiny built-in models."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = [b if b >= 2 else 32 for b in text.encode("utf-8")]
        return ([0] + raw) if add_special_tokens else raw

    def decode(self, tokens: Sequence[int], skip_special_tokens: bool = True) -> str:
        filtered = [
            t
            for t in tokens
            if 0 <= t < 256 and not (skip_special_tokens and t in (0, 1))
        ]
        return bytes(filtered).decode("utf-8", errors="replace")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_tiny_builtin_model(model_name: str) -> bool:
    return model_name.strip().lower() in TINY_BUILTIN_MODELS


def _unwrap_future(value: Any) -> Any:
    return value.result() if hasattr(value, "result") else value


def _encode_text(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(tok) for tok in ids]


def _decode_tokens(tokenizer: Any, tokens: Sequence[int]) -> str:
    ids = list(tokens)
    try:
        return str(tokenizer.decode(ids, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(ids))


def process_example(
    example: Mapping[str, str],
    tokenizer: Any,
    tinker_types: Any,
) -> Any:
    """Convert one English -> Pig Latin example into a shifted SFT ``types.Datum``."""
    prompt = f"English: {example['input']}\nPig Latin:"
    prompt_tokens = _encode_text(tokenizer, prompt, add_special_tokens=True)
    prompt_weights = [0.0] * len(prompt_tokens)

    completion = f" {example['output']}\n\n"
    completion_tokens = _encode_text(tokenizer, completion, add_special_tokens=False)
    completion_weights = [1.0] * len(completion_tokens)

    if not prompt_tokens or not completion_tokens:
        raise ValueError(
            f"Tokenizer produced empty tokens for Pig Latin example: {example['input']!r}"
        )

    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights

    # Causal LM next-token shift: predict tokens[1:] from tokens[:-1].
    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]
    target_weights = weights[1:]

    return tinker_types.Datum(
        model_input=tinker_types.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "weights": target_weights,
        },
    )


def _to_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        raw = value.tolist()
        if isinstance(raw, list):
            return [float(x) for x in raw]
        return [float(raw)]
    if hasattr(value, "data"):
        raw_data = value.data
        if isinstance(raw_data, list):
            return [float(x) for x in raw_data]
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    return []


def extract_finite_loss(
    fwdbwd_result: Any,
    datums: Sequence[Any],
) -> tuple[float, dict[str, float]]:
    """Compute weighted cross-entropy NLL from ForwardBackwardOutput and verify finiteness."""
    raw_metrics: dict[str, float] = {}
    metrics_obj = getattr(fwdbwd_result, "metrics", None)
    if isinstance(metrics_obj, Mapping):
        for key, value in metrics_obj.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                raw_metrics[str(key)] = float(value)

    total_weight = 0.0
    for datum in datums:
        loss_inputs = getattr(datum, "loss_fn_inputs", None) or {}
        total_weight += sum(_to_float_list(loss_inputs.get("weights")))

    outputs = getattr(fwdbwd_result, "loss_fn_outputs", None)
    if isinstance(outputs, Sequence) and len(outputs) == len(datums):
        weighted_nll = 0.0
        weight_sum = 0.0
        used_logprobs = False
        for output, datum in zip(outputs, datums):
            if not isinstance(output, Mapping) or "logprobs" not in output:
                continue
            logprobs = _to_float_list(output["logprobs"])
            loss_inputs = getattr(datum, "loss_fn_inputs", None) or {}
            weights = _to_float_list(loss_inputs.get("weights"))
            if len(logprobs) == len(weights) and logprobs:
                weighted_nll += -sum(lp * w for lp, w in zip(logprobs, weights))
                weight_sum += sum(weights)
                used_logprobs = True
        if used_logprobs and weight_sum > 0.0:
            loss_val = weighted_nll / weight_sum
            if math.isfinite(loss_val):
                return loss_val, raw_metrics

    for key in ("loss:mean", "loss", "train/loss"):
        if key in raw_metrics and math.isfinite(raw_metrics[key]):
            return raw_metrics[key], raw_metrics
    if "loss:sum" in raw_metrics and math.isfinite(raw_metrics["loss:sum"]):
        denom = total_weight if total_weight > 0.0 else 1.0
        return raw_metrics["loss:sum"] / denom, raw_metrics

    raise RuntimeError(
        f"ForwardBackwardOutput did not yield a finite scalar loss (metrics={raw_metrics})"
    )


def _model_param_hint(model_name: str) -> float:
    """Heuristic parameter count in billions for sorting smaller models first."""
    for part in model_name.replace("-", "_").replace("/", "_").split("_"):
        upper = part.upper()
        if upper.endswith("B") and len(upper) >= 2:
            try:
                return float(upper[:-1])
            except ValueError:
                pass
    return 1e9


def select_supported_model(
    capabilities: Any,
    *,
    requested: str | None,
    backend: str,
) -> tuple[str, list[str]]:
    """Select a trainable+sampleable model from server capabilities or honor an override."""
    supported_raw = getattr(capabilities, "supported_models", None) or []
    supported: list[str] = []
    trainable_supported: list[str] = []

    for item in supported_raw:
        name: str | None = None
        trainable: bool | None = None
        sampleable: bool | None = None
        if isinstance(item, Mapping):
            raw_name = item.get("model_name")
            if isinstance(raw_name, str) and raw_name:
                name = raw_name
            if isinstance(item.get("trainable"), bool):
                trainable = bool(item["trainable"])
            if isinstance(item.get("sampleable"), bool):
                sampleable = bool(item["sampleable"])
        elif isinstance(item, str) and item:
            name = item
        else:
            raw_name = getattr(item, "model_name", None)
            if isinstance(raw_name, str) and raw_name:
                name = raw_name
            raw_trainable = getattr(item, "trainable", None)
            if isinstance(raw_trainable, bool):
                trainable = raw_trainable
            raw_sampleable = getattr(item, "sampleable", None)
            if isinstance(raw_sampleable, bool):
                sampleable = raw_sampleable

        if name is None:
            continue
        supported.append(name)
        if trainable is not False and sampleable is not False:
            trainable_supported.append(name)

    if requested:
        return requested, supported

    pool = trainable_supported or supported
    if backend == "native_tinker":
        for candidate in PREFERRED_NATIVE_MODELS:
            if candidate in pool:
                return candidate, supported
        qwen_models = [model for model in pool if "qwen" in model.lower()]
        if qwen_models:
            qwen_models.sort(key=_model_param_hint)
            return qwen_models[0], supported
    elif backend == "envloop_tinker":
        for candidate in PREFERRED_ENVLOOP_MODELS:
            if candidate in pool:
                return candidate, supported

    if pool:
        return pool[0], supported

    raise RuntimeError(
        f"Server capabilities for backend={backend!r} returned no supported_models "
        "and no --base-model override was provided"
    )


def _extract_job_status(job_payload: Mapping[str, Any]) -> str:
    raw = job_payload.get("status")
    return raw.strip().lower() if isinstance(raw, str) else ""


def _extract_cleanup_confirmed(job_payload: Mapping[str, Any]) -> bool | None:
    training = job_payload.get("training")
    if isinstance(training, Mapping) and isinstance(training.get("cleanup_confirmed"), bool):
        return bool(training["cleanup_confirmed"])
    if isinstance(job_payload.get("cleanup_confirmed"), bool):
        return bool(job_payload["cleanup_confirmed"])
    return None


def _extract_cleanup_failed(job_payload: Mapping[str, Any]) -> bool:
    training = job_payload.get("training")
    if isinstance(training, Mapping) and training.get("cleanup_failed") is True:
        return True
    return job_payload.get("cleanup_failed") is True


def wait_for_job_cleanup(
    client: Any,
    job_id: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    """Wait until the managed Train Job reaches terminal status and ``cleanup_confirmed=True``."""
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] = {}
    while True:
        payload = client.jobs.status(job_id)
        if isinstance(payload, Mapping):
            last_payload = dict(payload)
        status = _extract_job_status(last_payload)
        cleanup_confirmed = _extract_cleanup_confirmed(last_payload)
        if _extract_cleanup_failed(last_payload):
            raise RuntimeError(
                f"Train Job {job_id} reported cleanup_failed=True (status={status!r})"
            )
        if status in TERMINAL_STATUSES and cleanup_confirmed is True:
            if status not in EXPECTED_STOPPED_STATUSES:
                raise RuntimeError(
                    f"Train Job {job_id} ended in unexpected terminal status: {status!r}"
                )
            return {
                "job_id": job_id,
                "final_status": status,
                "cleanup_confirmed": True,
                "job_type": last_payload.get("type"),
            }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Train Job {job_id} did not reach terminal status with cleanup_confirmed=True "
                f"within {timeout}s (last_status={status!r}, "
                f"cleanup_confirmed={cleanup_confirmed!r})"
            )
        time.sleep(min(1.0, remaining))


def _redact(value: Any, secrets: Sequence[str]) -> Any:
    active = [secret for secret in secrets if secret]
    if isinstance(value, str):
        redacted = value
        for secret in active:
            redacted = redacted.replace(secret, "[redacted]")
        return redacted
    if isinstance(value, list):
        return [_redact(item, active) for item in value]
    if isinstance(value, dict):
        return {str(key): _redact(item, active) for key, item in value.items()}
    return value


def write_receipt_atomic(
    path: Path,
    payload: Mapping[str, Any],
    *,
    secrets: Sequence[str] = (),
) -> Path:
    """Atomically write a sanitized JSON receipt with restricted 0600 permissions."""
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _redact(dict(payload), secrets)
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex[:8]}.partial")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(sanitized, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
            )
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def validate_config(args: argparse.Namespace) -> None:
    """Validate CLI arguments and embedded Pig Latin dataset offline."""
    if not EXAMPLES:
        raise ValueError("EXAMPLES must not be empty")
    for idx, example in enumerate(EXAMPLES):
        if not example.get("input", "").strip() or not example.get("output", "").strip():
            raise ValueError(f"Example at index {idx} must have non-empty input and output")
    if args.rank < 1:
        raise ValueError("--rank must be a positive integer")
    if args.steps < 1:
        raise ValueError("--steps must be a positive integer")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be a positive finite float")
    if not args.prompt.strip():
        raise ValueError("--prompt must be a non-empty string")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be a positive integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be a positive finite float")
    if not math.isfinite(args.cleanup_timeout) or args.cleanup_timeout <= 0:
        raise ValueError("--cleanup-timeout must be a positive finite float")
    if args.base_model is not None and not args.base_model.strip():
        raise ValueError("--base-model must be a non-empty string when provided")
    if args.api_url is not None and not args.api_url.strip():
        raise ValueError("--api-url must be a non-empty string when provided")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Build a deterministic offline JSON plan without making API calls."""
    selected_backends = list(BACKENDS) if args.backend == "both" else [args.backend]
    return {
        "schema": "rsi_cookbook.tinker_sft_quickstart.plan/v1",
        "tutorial": "tutorials/tinker_sft_quickstart.py",
        "compatibility": "tinker-compatible",
        "backends": selected_backends,
        "base_model": args.base_model,
        "default_model_policy": {
            "native_tinker": PREFERRED_NATIVE_MODELS[0],
            "envloop_tinker": PREFERRED_ENVLOOP_MODELS[0],
        },
        "lora_rank": args.rank,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "loss_fn": "cross_entropy",
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "examples_count": len(EXAMPLES),
        "examples": [dict(example) for example in EXAMPLES],
        "api_url": args.api_url,
        "output": str(args.output) if args.output is not None else None,
        "route_template": "/v1/jobs/{job_id}/train/tinker/api/v1/*",
        "requires_extra": 'envloop-cli[train]',
    }


def run_backend(
    client: Any,
    *,
    backend: str,
    base_model: str | None,
    rank: int,
    steps: int,
    learning_rate: float,
    prompt: str,
    max_tokens: int,
    seed: int,
    timeout: float,
    cleanup_timeout: float,
) -> dict[str, Any]:
    """Run the full Pig Latin LoRA SFT quickstart against one EnvLoop Tinker-compatible backend."""
    from envloop.tinker import types as tinker_types

    started_at = _utc_now()
    step_records: list[dict[str, Any]] = []
    job_id: str | None = None
    selected_model: str | None = None
    supported_models_count = 0
    checkpoint_info: dict[str, Any] | None = None
    sample_info: dict[str, Any] | None = None

    with client.tinker.service_client(
        backend=backend,
        base_model=base_model,
        lora_rank=rank,
        ready_timeout=timeout,
    ) as service:
        job_id = str(getattr(service, "job_id", "") or "")
        if not job_id:
            raise RuntimeError(f"service_client(backend={backend!r}) did not expose job_id")

        capabilities = service.get_server_capabilities()
        selected_model, supported_models = select_supported_model(
            capabilities,
            requested=base_model,
            backend=backend,
        )
        supported_models_count = len(supported_models)
        print(
            f"[{backend}] Train Job ready: job_id={job_id} model={selected_model} "
            f"(supported={supported_models_count}, lora_rank={rank})",
            flush=True,
        )

        training_client = _unwrap_future(
            service.create_lora_training_client(
                base_model=selected_model,
                rank=rank,
                seed=seed,
            )
        )
        is_tiny_builtin = _is_tiny_builtin_model(selected_model)
        tokenizer: Any = (
            _ByteLevelTokenizer() if is_tiny_builtin else training_client.get_tokenizer()
        )
        processed_examples = [
            process_example(example, tokenizer, tinker_types) for example in EXAMPLES
        ]

        for step in range(1, steps + 1):
            step_start = time.monotonic()
            fwdbwd_future = training_client.forward_backward(
                processed_examples,
                "cross_entropy",
            )
            optim_future = training_client.optim_step(
                tinker_types.AdamParams(learning_rate=learning_rate)
            )
            fwdbwd_result = fwdbwd_future.result()
            optim_result = optim_future.result()

            loss_val, raw_metrics = extract_finite_loss(fwdbwd_result, processed_examples)
            if not math.isfinite(loss_val):
                raise RuntimeError(f"[{backend}] Step {step} returned non-finite loss: {loss_val}")

            optim_metrics_obj = getattr(optim_result, "metrics", None)
            optim_metrics = (
                dict(optim_metrics_obj) if isinstance(optim_metrics_obj, Mapping) else {}
            )
            duration_s = round(time.monotonic() - step_start, 3)
            step_records.append(
                {
                    "step": step,
                    "loss": loss_val,
                    "metrics": raw_metrics,
                    "optim_metrics": optim_metrics,
                    "duration_seconds": duration_s,
                }
            )
            print(
                f"[{backend}] step {step}/{steps}: loss={loss_val:.6f} ({duration_s}s)",
                flush=True,
            )

        checkpoint_name = f"pig-latin-{backend}-{uuid4().hex[:8]}"
        save_result = training_client.save_weights_for_sampler(name=checkpoint_name).result()
        sampler_path = getattr(save_result, "path", None)
        if not isinstance(sampler_path, str) or not sampler_path.strip():
            raise RuntimeError(
                f"[{backend}] save_weights_for_sampler returned empty path: {save_result!r}"
            )
        checkpoint_info = {
            "name": checkpoint_name,
            "path": sampler_path,
        }
        print(f"[{backend}] saved sampler weights: {sampler_path}", flush=True)

        sampling_client = _unwrap_future(
            service.create_sampling_client(model_path=sampler_path)
        )
        prompt_tokens = _encode_text(tokenizer, prompt, add_special_tokens=True)
        prompt_input = tinker_types.ModelInput.from_ints(prompt_tokens)
        sampling_params = tinker_types.SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            stop=None if is_tiny_builtin else ["\n"],
        )
        sample_result = sampling_client.sample(
            prompt=prompt_input,
            num_samples=1,
            sampling_params=sampling_params,
        ).result()

        sequences = getattr(sample_result, "sequences", None) or []
        if not sequences:
            raise RuntimeError(f"[{backend}] sample() returned zero sequences")
        first_sequence = sequences[0]
        sampled_tokens = [int(tok) for tok in (getattr(first_sequence, "tokens", None) or [])]
        if not sampled_tokens:
            raise RuntimeError(f"[{backend}] sample() returned zero tokens")
        decoded_text = _decode_tokens(tokenizer, sampled_tokens)
        if not is_tiny_builtin and not decoded_text.strip():
            raise RuntimeError(
                f"[{backend}] sample() decoded empty text from tokens={sampled_tokens!r}"
            )
        stop_reason = str(getattr(first_sequence, "stop_reason", ""))
        sample_info = {
            "prompt": prompt,
            "tokens_count": len(sampled_tokens),
            "decoded_text": decoded_text,
            "stop_reason": stop_reason,
        }
        print(f"[{backend}] prompt: {prompt!r}", flush=True)
        print(f"[{backend}] prediction: {decoded_text!r} ({len(sampled_tokens)} tokens)", flush=True)

    assert job_id is not None
    cleanup = wait_for_job_cleanup(client, job_id, timeout=cleanup_timeout)
    print(
        f"[{backend}] Job {job_id} finished: status={cleanup['final_status']}, "
        f"cleanup_confirmed={cleanup['cleanup_confirmed']}",
        flush=True,
    )

    initial_loss = float(step_records[0]["loss"])
    final_loss = float(step_records[-1]["loss"])
    return {
        "backend": backend,
        "status": "passed",
        "started_at": started_at,
        "finished_at": _utc_now(),
        "job_id": job_id,
        "model": selected_model,
        "supported_models_count": supported_models_count,
        "lora_rank": rank,
        "learning_rate": learning_rate,
        "steps": step_records,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decreased": final_loss < initial_loss if len(step_records) > 1 else None,
        "checkpoint": checkpoint_info,
        "sample": sample_info,
        "cleanup": cleanup,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the EnvLoop Tinker-compatible Supervised Fine-Tuning (SFT) "
            "Quickstart (Pig Latin LoRA)."
        )
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print deterministic offline configuration and examples as JSON without API calls.",
    )
    parser.add_argument(
        "--backend",
        choices=(*BACKENDS, "both"),
        default="native_tinker",
        help=(
            "Tinker-compatible backend to run: native_tinker (external Tinker-compatible "
            "passthrough, default), envloop_tinker (EnvLoop self-hosted worker), or both."
        ),
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help=(
            "Optional base model override. When omitted, auto-selects from "
            "get_server_capabilities() (e.g. Qwen/Qwen3.5-4B for native_tinker, "
            "envloop/tiny-gpt2 for envloop_tinker)."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=8,
        help="LoRA rank (default: 8).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=6,
        help="Number of SFT forward_backward + optim_step iterations (default: 6).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Adam learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt to sample after fine-tuning (default: 'English: coffee break\\nPig Latin:').",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
        help="Maximum tokens to generate during sampling (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for LoRA adapter initialization (default: 0).",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional EnvLoop API URL override (defaults to ENVLOOP_BASE_URL or el auth login).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for HTTP requests and Train Job readiness (default: 300).",
    )
    parser.add_argument(
        "--cleanup-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for terminal status and cleanup_confirmed=True after close (default: 60).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional path (e.g. outputs/tinker_sft_receipt.json) to write an atomic "
            "sanitized JSON receipt. No file is written by default."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_config(args)
    except ValueError as error:
        parser.error(str(error))

    if args.plan:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return 0

    from envloop import Client

    selected_backends: tuple[str, ...] = (
        BACKENDS if args.backend == "both" else (args.backend,)
    )
    receipt: dict[str, Any] = {
        "schema": "rsi_cookbook.tinker_sft_quickstart.receipt/v1",
        "tutorial": "tutorials/tinker_sft_quickstart.py",
        "compatibility": "tinker-compatible",
        "status": "running",
        "started_at": _utc_now(),
        "finished_at": None,
        "requested_backend": args.backend,
        "backends": {},
    }
    secrets: list[str] = []
    env_api_key = os.environ.get("ENVLOOP_API_KEY")
    if env_api_key:
        secrets.append(env_api_key)

    try:
        with Client.remote(args.api_url, timeout=args.timeout) as client:
            transport_secret = getattr(getattr(client, "_transport", None), "secret", None)
            if isinstance(transport_secret, str) and transport_secret:
                secrets.append(transport_secret)
            for backend in selected_backends:
                receipt["backends"][backend] = run_backend(
                    client,
                    backend=backend,
                    base_model=args.base_model,
                    rank=args.rank,
                    steps=args.steps,
                    learning_rate=args.learning_rate,
                    prompt=args.prompt,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    timeout=args.timeout,
                    cleanup_timeout=args.cleanup_timeout,
                )
        receipt["status"] = "passed"
        receipt["finished_at"] = _utc_now()
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = _redact(f"{type(error).__name__}: {error}", secrets)
        receipt["finished_at"] = _utc_now()
        if args.output is not None:
            written = write_receipt_atomic(args.output, receipt, secrets=secrets)
            print(f"Wrote failure receipt: {written}", flush=True)
        raise

    if args.output is not None:
        written = write_receipt_atomic(args.output, receipt, secrets=secrets)
        print(f"Wrote receipt: {written}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
