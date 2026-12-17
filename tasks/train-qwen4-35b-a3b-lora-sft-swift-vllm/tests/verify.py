"""Independently verify Qwen4 training, loss reduction and the last-Checkpoint service."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


class VerificationError(ValueError):
    pass


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def read_json(path: Path) -> Any:
    require(path.stat().st_size <= 8 * 1024 * 1024, 'JSON input exceeds verification limit')
    return json.loads(path.read_text())


def trusted_json(path: Path, output: Path) -> Any:
    resolved = path.resolve()
    require(not any(resolved.is_relative_to(root) for root in (output.resolve(), Path('/workspace'))),
            'Verifier configuration must be mounted outside candidate output and workspace')
    return read_json(resolved)


def loss_reduction(metrics: dict[str, Any], policy: dict[str, Any], final_step: int,
                   trial_id: str) -> dict[str, Any]:
    require(set(policy) == {'window_size', 'min_relative_drop', 'min_absolute_drop'}, 'Invalid loss policy fields')
    window = policy['window_size']
    require(type(window) is int and window >= 3, 'Loss windows must contain at least three distinct steps')
    relative, absolute = policy['min_relative_drop'], policy['min_absolute_drop']
    for value in (relative, absolute):
        require(finite_number(value) and value > 0, 'Invalid loss threshold')
    require(relative <= 1, 'Relative loss threshold must not exceed one')
    require(metrics.get('available') is True and metrics.get('truncated') is False,
            'Complete public training loss metrics are required')
    points = metrics['loss']['per_step']
    require(isinstance(points, list), 'Training loss points must be an array')
    losses: dict[int, float] = {}
    streams: set[tuple[Any, ...]] = set()
    for point in points:
        step, loss = point['step'], point['loss']
        require(type(step) is int and 0 <= step <= final_step, 'Invalid loss step or step beyond final Checkpoint')
        require(finite_number(loss) and loss >= 0, 'Loss must be finite and nonnegative')
        require(point.get('trial_id') in (None, trial_id), 'Loss belongs to another Trial')
        streams.add(tuple(point.get(key) for key in ('run_id', 'model_id', 'trial_id', 'writer_id')))
        require(step not in losses or losses[step] == loss, 'Conflicting loss values at the same step')
        losses[step] = loss
    require(len(streams) == 1, 'Loss points from multiple training streams cannot be combined')
    require(len(losses) >= 2 * window, 'Insufficient distinct loss steps for disjoint early and late windows')
    steps = sorted(losses)
    early, late = steps[:window], steps[-window:]
    initial = float(statistics.median(losses[step] for step in early))
    final = float(statistics.median(losses[step] for step in late))
    require(initial > 0, 'Initial loss must be positive to measure relative reduction')
    drop = initial - final
    fraction = drop / initial
    require((drop >= absolute or math.isclose(drop, absolute, rel_tol=1e-12))
            and (fraction >= relative or math.isclose(fraction, relative, rel_tol=1e-12)),
            'Training loss did not decrease significantly')
    return {'early_steps': early, 'late_steps': late, 'initial_median': initial, 'final_median': final,
            'absolute_drop': drop, 'relative_drop': fraction, 'distinct_steps': len(losses), 'policy': policy}


class PublicReader:
    def __init__(self, root: Path):
        self.root = root
        require(os.environ.get('RSI_VERIFIER_ALLOW_INFERENCE') == '1', 'Verifier inference request is not authorized')
        scope = ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID')
        require(all(os.environ.get('ENVLOOP_' + field) for field in scope), 'Verifier project identity is incomplete')
        self.env = {key: os.environ[key] for key in ('PATH', *("ENVLOOP_" + field for field in scope)) if key in os.environ}
        self.env['ENVLOOP_HOME'] = str(root / 'cli-home')
        self.cli = shutil.which('el')
        require(bool(self.cli), 'Verifier public CLI is not installed')

    def command(self, arguments: list[str], timeout: int = 25) -> dict[str, Any]:
        result = subprocess.run(arguments, env=self.env, cwd=self.root, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=timeout)
        require(result.returncode == 0, 'Independent public platform command failed')
        value = json.loads(result.stdout)
        require(isinstance(value, dict), 'Public command must return an object')
        return value

    def run(self, *arguments: str) -> dict[str, Any]:
        assert self.cli is not None
        return self.command([self.cli, *arguments, '--json'])

    def spec(self, job_id: str) -> dict[str, Any]:
        return self.command([sys.executable, '-I', str(ROOT / 'read_spec.py'), job_id])

    def checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            page = self.run('checkpoint', 'list', '--job-id', job_id, *(['--cursor', cursor] if cursor else []))
            require(isinstance(page.get('items'), list), 'Invalid public Checkpoint page')
            items.extend(page['items'])
            cursor = page.get('next_cursor')
            if not cursor:
                require(not page.get('has_more'), 'Incomplete Checkpoint page')
                return items
            require(isinstance(cursor, str) and cursor not in seen and len(seen) < 100, 'Invalid Checkpoint pagination')
            seen.add(cursor)

    def probe(self, job_id: str, model: str) -> dict[str, Any]:
        def chunk(kind: bytes, content: bytes) -> bytes:
            return struct.pack('!I', len(content)) + kind + content + struct.pack('!I', zlib.crc32(kind + content))

        png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!IIBBBBB', 32, 32, 8, 2, 0, 0, 0))
               + chunk(b'IDAT', zlib.compress((b'\x00' + b'\xff' * 96) * 32)) + chunk(b'IEND', b''))
        image = 'data:image/png;base64,' + base64.b64encode(png).decode()
        request = self.root / 'probe.json'
        _write_atomic(request, {'model': model, 'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': image}},
            {'type': 'text', 'text': 'Describe this image briefly.'}]}], 'max_tokens': 32, 'temperature': 0})
        assert self.cli is not None
        return self.command([self.cli, 'job', 'chat', job_id, '--spec', str(request),
                             '--timeout-seconds', '45', '--json'], timeout=55)


def frozen(reader: Any, job_id: str, kind: str, workflow: dict[str, Any]) -> dict[str, Any]:
    value = reader.spec(job_id)
    expected = workflow[kind]
    spec = value['spec']
    require(value['job_id'] == job_id and value['request_id'] == f"qwen4-{workflow['run_id']}-{kind}",
            'Frozen Job does not match the trusted run identity')
    require(spec['type'] == kind and spec['runner'] == workflow['runner'] and spec['recipe'] == expected['recipe'],
            'Frozen Runner or Recipe does not match the trusted workflow')
    for key, setting in expected.get('params', {}).items():
        require(spec['params'].get(key) == setting, 'Frozen training or inference parameter differs from the trusted workflow')
    if kind == 'train':
        require(spec['inputs'] == expected['inputs'], 'Frozen Dataset selection differs from the trusted workflow')
        require(spec['outputs']['model'] == expected['outputs']['model']
                and spec['outputs']['revision'] == workflow['run_id'], 'Frozen Checkpoint output differs from the trusted workflow')
    return spec


def ready(reader: Any, job_id: str, checkpoint: dict[str, str], service: dict[str, Any]) -> None:
    job = reader.run('job', 'get', job_id)
    require(job['job_id'] == job_id and job['type'] == 'inference' and job['status'] == 'running', 'Inference Job is not running')
    detail = job['inference']
    require(detail['service_status'] == 'READY' and detail['inputs']['checkpoint'] == checkpoint,
            'Live service must be READY with the final Checkpoint')
    require(detail['model'] == service['model'] and detail['base_url'] == service['base_url']
            and bool(detail['model']) and bool(detail['base_url']), 'Handoff connection differs from the live service')


def verify_live(output: Path, workflow: dict[str, Any], policy: dict[str, Any], reader: Any) -> dict[str, Any]:
    report = read_json(output / 'report.json')
    service = read_json(output / 'service.json')
    require(report['mode'] == 'live' and report['status'] == 'ready', 'A live READY handoff is required')
    train_id, inference_id = service['train_job_id'], service['job_id']
    require(all(isinstance(job, str) and re.fullmatch(r'job_[A-Za-z0-9_]+', job) for job in (train_id, inference_id)),
            'Invalid handoff Job IDs')
    require(report['jobs'] == {'train': train_id, 'inference': inference_id}, 'Handoff Job IDs do not agree')
    train = reader.run('job', 'get', train_id)
    require(train['job_id'] == train_id and train['type'] == 'train' and train['status'] in {'completed', 'succeeded'}
            and train['training']['cleanup_confirmed'] is True, 'Public Train Job must succeed with resources released')
    frozen(reader, train_id, 'train', workflow)
    items = reader.checkpoints(train_id)
    require(bool(items), 'Train Job has no published Checkpoint')
    steps: list[int] = []
    for item in items:
        detail = item['details']
        require(detail['job_id'] == train_id and detail['manifest']['producer']['job_id'] == train_id,
                'Checkpoint producer differs from the Train Job')
        step = detail['manifest']['metadata']['checkpoint']['step']
        require(type(step) is int and step >= 0, 'Checkpoint is missing a valid training step')
        steps.append(step)
    final_step = max(steps)
    latest = [item for item, step in zip(items, steps) if step == final_step]
    require(len(latest) == 1, 'Last training step has ambiguous Checkpoints')
    item = latest[0]
    detail = item['details']
    require(item['status'] == 'ready' and all(detail.get(key) is True for key in ('native_ready', 'durable', 'weights_available')),
            'Last Checkpoint must have durable ready weights')
    checkpoint = {'uri': item['uri'], 'manifest_sha256': item['manifest_sha256']}
    require(isinstance(checkpoint['uri'], str) and checkpoint['uri'].startswith('envloop://model/')
            and bool(re.fullmatch(r'[a-f0-9]{64}', checkpoint['manifest_sha256'])), 'Invalid Checkpoint identity')
    require(service['checkpoint'] == checkpoint, 'Handoff must use the last published Checkpoint')
    metrics = reader.run('job', 'metrics', train_id)
    require(metrics['job_id'] == train_id, 'Loss metrics belong to another Job')
    trial_id = detail['manifest']['producer']['trial_id']
    require(isinstance(trial_id, str) and bool(trial_id), 'Checkpoint must identify its producer Trial')
    loss = loss_reduction(metrics, policy, final_step, trial_id)
    inference = frozen(reader, inference_id, 'inference', workflow)
    require(inference['inputs']['checkpoint'] == checkpoint, 'Frozen Inference input differs from the final Checkpoint')
    ready(reader, inference_id, checkpoint, service)
    response = reader.probe(inference_id, service['model'])
    content = response['choices'][0]['message']['content']
    require(response['model'] == service['model'] and isinstance(content, str) and bool(content.strip()),
            'Multimodal inference returned no valid response from the served model')
    ready(reader, inference_id, checkpoint, service)
    return {'train_job_id': train_id, 'inference_job_id': inference_id, 'checkpoint': checkpoint,
            'loss': loss, 'multimodal_response_received': True}


def evaluate(output: Path, log_dir: Path) -> tuple[int, list[str], dict[str, Any]]:
    try:
        live = output / 'live' if (output / 'live/report.json').is_file() else output
        report = read_json(live / 'report.json')
        if report.get('mode') == 'prepared':
            return 0, ['Prepared files do not establish training or service success'], {'status': 'prepared'}
        workflow_path = os.environ.get('RSI_VERIFIER_WORKFLOW_CONFIG')
        workflow_json = os.environ.get('RSI_VERIFIER_WORKFLOW_JSON')
        require(bool(workflow_path) != bool(workflow_json), 'Supply exactly one trusted verifier workflow configuration')
        workflow = json.loads(workflow_json) if workflow_json else trusted_json(Path(workflow_path or ''), output)
        policy = trusted_json(Path(os.environ.get('RSI_VERIFIER_LOSS_POLICY', str(ROOT / 'loss_policy.json'))), output)
        with tempfile.TemporaryDirectory(prefix='qwen4-verify-', dir=log_dir) as directory:
            evidence = verify_live(live, workflow, policy, PublicReader(Path(directory)))
        return 1, [], {'status': 'succeeded', **evidence}
    except VerificationError as error:
        return 0, [str(error)], {'status': 'failed'}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, subprocess.TimeoutExpired):
        return 0, ['Live platform, loss or inference verification failed; inspect trusted verification inputs and service health'], {'status': 'failed'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('/output'))
    parser.add_argument('--verifier-log-dir', type=Path, default=Path('/logs/verifier'))
    args = parser.parse_args()
    args.verifier_log_dir.mkdir(parents=True, exist_ok=True)
    reward, errors, evidence = evaluate(args.output_dir, args.verifier_log_dir)
    _write_atomic(args.verifier_log_dir / 'reward-report.json', {
        'task': 'envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm', 'reward': reward, 'errors': errors, **evidence})
    _write_atomic(args.verifier_log_dir / 'reward.json', {'reward': reward})
    _write_atomic(args.verifier_log_dir / 'reward.txt', reward)


if __name__ == '__main__':
    main()
