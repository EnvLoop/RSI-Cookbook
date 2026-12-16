"""Verifier for envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm deliverables in /output."""

import argparse
import base64
import json
from pathlib import Path
from typing import Any


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    required_paths = (
        output_dir / "dataset.json",
        output_dir / "dataset/records.jsonl",
        output_dir / "image-chat.json",
        output_dir / "text-chat.json",
        output_dir / "train.job.json",
        output_dir / "inference.job.json",
        output_dir / "report.json",
    )
    for req in required_paths:
        if not req.is_file():
            errors.append(f"Missing required deliverable: {req.relative_to(output_dir).as_posix()}")
    if errors:
        return 0, errors

    try:
        dataset = json.loads((output_dir / "dataset.json").read_text(encoding="utf-8"))
        records = [json.loads(line) for line in (output_dir / "dataset/records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        image_chat = json.loads((output_dir / "image-chat.json").read_text(encoding="utf-8"))
        text_chat = json.loads((output_dir / "text-chat.json").read_text(encoding="utf-8"))
        train_job = json.loads((output_dir / "train.job.json").read_text(encoding="utf-8"))
        infer_job = json.loads((output_dir / "inference.job.json").read_text(encoding="utf-8"))
        report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse deliverables: {exc}"]

    if not isinstance(dataset, dict) or dataset.get("schema") != "envloop.dataset/v1":
        errors.append("dataset.json must declare schema='envloop.dataset/v1'")
    if len(records) != 8:
        errors.append(f"Expected 8 multimodal records in dataset/records.jsonl, got {len(records)}")
    else:
        images = records[0].get("images") if isinstance(records[0], dict) else None
        if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], str):
            errors.append("Multimodal record must include one base64 PNG image")
        else:
            raw_png = base64.b64decode(images[0])
            if not raw_png.startswith(b"\x89PNG\r\n\x1a\n"):
                errors.append("Decoded record image is not a valid PNG")

    for name, chat in (("image-chat.json", image_chat), ("text-chat.json", text_chat)):
        if not isinstance(chat, dict) or chat.get("temperature") != 0:
            errors.append(f"{name} must set temperature=0")

    for name, job, expected_type in (("train.job.json", train_job, "train"), ("inference.job.json", infer_job, "inference")):
        spec = job.get("spec") if isinstance(job, dict) else None
        if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != expected_type:
            errors.append(f"{name} must contain a valid envloop.job/v2 {expected_type} spec")

    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": "envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
