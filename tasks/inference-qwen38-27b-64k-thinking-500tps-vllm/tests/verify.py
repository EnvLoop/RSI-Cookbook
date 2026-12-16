"""Verifier for envloop/inference-qwen38-27b-64k-thinking-500tps-vllm deliverables in /output."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

TASK_NAME = "envloop/inference-qwen38-27b-64k-thinking-500tps-vllm"
EXPECTED_MODEL = "Qwen/Qwen3.8-27B"
EXPECTED_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
NONCE_PREFIX_RE = re.compile(r"^[0-9a-f]{32}\s+REQUEST-NONCE\s+[0-9a-f]{32}\b")


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    required = (
        "inference.job.json",
        "bench.job.json",
        "protocol.json",
        "recipe-config.json",
        "probe-chat.json",
        "report.json",
    )
    for name in required:
        if not (output_dir / name).is_file():
            errors.append(f"Missing required deliverable: {name}")
    if errors:
        return 0, errors

    try:
        infer_job = json.loads((output_dir / "inference.job.json").read_text(encoding="utf-8"))
        bench_job = json.loads((output_dir / "bench.job.json").read_text(encoding="utf-8"))
        protocol = json.loads((output_dir / "protocol.json").read_text(encoding="utf-8"))
        recipe_cfg = json.loads((output_dir / "recipe-config.json").read_text(encoding="utf-8"))
        probe_chat = json.loads((output_dir / "probe-chat.json").read_text(encoding="utf-8"))
        report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse deliverables: {exc}"]

    for fname, obj, expected_type in (
        ("inference.job.json", infer_job, "inference"),
        ("bench.job.json", bench_job, "bench"),
    ):
        spec = obj.get("spec") if isinstance(obj, dict) else None
        if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != expected_type:
            errors.append(f"{fname} must contain a valid envloop.job/v2 {expected_type} spec")

    if isinstance(infer_job, dict) and isinstance(infer_job.get("spec"), dict):
        res = infer_job["spec"].get("resources")
        params = infer_job["spec"].get("params")
        if not isinstance(res, dict) or res.get("gpus") != 4 or res.get("gpu_type") != "H100":
            errors.append("inference.job.json must request 4x H100")
        if not isinstance(params, dict) or params.get("max_model_len") != 65536 or params.get("tensor_parallel_size") != 4:
            errors.append("inference.job.json must set max_model_len=65536 and tensor_parallel_size=4")

    if not isinstance(protocol, dict):
        errors.append("protocol.json must be a JSON object")
    else:
        if (protocol.get("thinking_policy") or {}).get("enable_thinking") is not True:
            errors.append("protocol.json must set thinking_policy.enable_thinking=true")
        if (protocol.get("cold_prefix_policy") or {}).get("enable_prefix_caching") is not False:
            errors.append("protocol.json must set cold_prefix_policy.enable_prefix_caching=false")
        if (protocol.get("context_window") or {}).get("max_model_len") != 65536:
            errors.append("protocol.json must set context_window.max_model_len=65536")

    if not isinstance(recipe_cfg, dict):
        errors.append("recipe-config.json must be a JSON object")
    else:
        if recipe_cfg.get("model") != EXPECTED_MODEL or recipe_cfg.get("revision") != EXPECTED_REVISION:
            errors.append("recipe-config.json must pin Qwen/Qwen3.8-27B revision")
        if recipe_cfg.get("tensor_parallel_size") != 4 or recipe_cfg.get("max_model_len") != 65536:
            errors.append("recipe-config.json must set tensor_parallel_size=4 and max_model_len=65536")
        ea = recipe_cfg.get("engine_args")
        if not isinstance(ea, dict):
            errors.append("recipe-config.json must include engine_args")
        else:
            if ea.get("enforce_eager") is not False:
                errors.append("engine_args.enforce_eager must be false")
            if ea.get("quantization") != "fp8" or ea.get("kv_cache_dtype") != "fp8":
                errors.append("engine_args must enable FP8 weights and FP8 KV cache")
            if ea.get("enable_prefix_caching") is not False:
                errors.append("engine_args.enable_prefix_caching must be false for cold-prefix enforcement")
            if ea.get("language_model_only") is not True:
                errors.append("engine_args.language_model_only must be true")
            if ea.get("gdn_prefill_backend") != "triton":
                errors.append("engine_args.gdn_prefill_backend must be 'triton'")
            if ea.get("reasoning_parser") != "qwen3":
                errors.append("engine_args.reasoning_parser must be 'qwen3'")
            spec_cfg = ea.get("speculative_config")
            if not isinstance(spec_cfg, dict) or spec_cfg.get("method") != "mtp" or spec_cfg.get("num_speculative_tokens") != 3:
                errors.append("engine_args.speculative_config must enable native MTP-3")

    if not isinstance(probe_chat, dict) or probe_chat.get("temperature") != 0:
        errors.append("probe-chat.json must set temperature=0")
    else:
        if (probe_chat.get("chat_template_kwargs") or {}).get("enable_thinking") is not True:
            errors.append("probe-chat.json must set chat_template_kwargs.enable_thinking=true")
        msgs = probe_chat.get("messages")
        if not isinstance(msgs, list) or not msgs or not isinstance(msgs[0], dict) or not isinstance(msgs[0].get("content"), str):
            errors.append("probe-chat.json must include a string user message")
        elif not NONCE_PREFIX_RE.search(msgs[0]["content"]):
            errors.append("probe-chat.json user message must begin at byte 0 with a 128-bit cold-prefix nonce")

    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")
    elif not isinstance(report.get("reference_best_tps_c16_min"), (int, float)) or float(report["reference_best_tps_c16_min"]) < 500.0:
        errors.append("report.json must record reference_best_tps_c16_min >= 500.0")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": TASK_NAME,
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
