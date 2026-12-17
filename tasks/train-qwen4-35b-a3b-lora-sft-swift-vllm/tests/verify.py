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
    live = output_dir / 'live' if (output_dir / 'live/report.json').is_file() else output_dir
    try:
        report = json.loads((live / 'report.json').read_text())
        if report.get('mode') == 'live':
            return verify_handoff(live, report)
    except (OSError, ValueError, AttributeError):
        pass
    errors: list[str] = []
    required_paths = (
        output_dir / "dataset.json",
        output_dir / "dataset/records.jsonl",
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

    for name, job, expected_type in (("train.job.json", train_job, "train"), ("inference.job.json", infer_job, "inference")):
        spec = job.get("spec") if isinstance(job, dict) else None
        if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != expected_type:
            errors.append(f"{name} must contain a valid envloop.job/v2 {expected_type} spec")

    checkpoint = infer_job.get('spec', {}).get('inputs', {}).get('checkpoint', {})
    if not checkpoint.get('uri', '').startswith('envloop://model/') or not checkpoint.get('manifest_sha256'):
        errors.append('Inference must require the training Checkpoint URI and manifest')
    if not isinstance(report, dict) or report.get("status") != "prepared" or report.get('mode') != 'prepared':
        errors.append("Offline Oracle must record mode/status='prepared', not live execution success")

    return (1 if not errors else 0), errors


def verify_handoff(output_dir: Path, report: dict[str, Any]) -> tuple[int, list[str]]:
    try:
        def read(name: str) -> Any:
            return json.loads((output_dir / name).read_text())

        train = read('train-final.json')
        service = read('service.json')
        inference = read('inference-ready.json')
        checkpoint = read('checkpoint.json')
        request = read('inference-request.json')
        items = read('checkpoints.json')['items']
        selected = [item for item in items if item['uri'] == checkpoint['uri']]
        if len(selected) != 1:
            raise ValueError('Selected Checkpoint must appear exactly once in the complete list')
        steps = [item['details']['manifest']['metadata']['checkpoint']['step'] for item in items]
        final = selected[0]
        if final['details']['manifest']['metadata']['checkpoint']['step'] != max(steps):
            raise ValueError('Service must use the last training step')
        if any(item['details']['manifest']['producer']['job_id'] != train['job_id'] for item in items):
            raise ValueError('Checkpoint producer does not match the Train Job')
        valid = (
            report['status'] == 'ready' and train['status'] in {'completed', 'succeeded'}
            and train['training']['cleanup_confirmed'] is True
            and report['jobs'] == {'train': train['job_id'], 'inference': service['job_id']}
            and read('train-submit.json')['job_id'] == train['job_id']
            and read('inference-submit.json')['job_id'] == service['job_id']
            and service['train_job_id'] == train['job_id']
            and inference['job_id'] == service['job_id']
            and inference['inference']['service_status'] == 'READY'
            and final['manifest_sha256'] == checkpoint['manifest_sha256']
            and request['spec']['inputs']['checkpoint'] == checkpoint
            and inference['inference']['inputs']['checkpoint'] == checkpoint == service['checkpoint']
            and service['model'] == inference['inference']['model']
            and service['base_url'] == inference['inference']['base_url']
            and bool(service['model']) and bool(service['base_url'])
        )
        if not valid:
            raise ValueError('Live handoff receipts do not agree on successful training, last Checkpoint and READY service')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return 0, [str(exc)]
    return 1, []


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
