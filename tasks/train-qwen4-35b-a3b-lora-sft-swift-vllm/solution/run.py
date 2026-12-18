"""Train an external Dataset and hand off a service using the last published Checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from configure import last_checkpoint, object_value, render_requests, text_value


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def execute(config: dict[str, Any], environment: Path, output: Path, runner: Any,
            train_timeout: float, inference_timeout: float) -> dict[str, Any]:
    from rsi_cookbook.cli import ElCommandError

    requests = render_requests(config, environment)
    owned: list[tuple[str, str]] = []
    pending: tuple[str, str] | None = None
    report: dict[str, Any] = {'mode': 'live', 'status': 'running', 'jobs': {}}

    def submit(kind: str, request: dict[str, Any]) -> str:
        nonlocal pending
        path = output / f'{kind}-request.json'
        write_json(path, request)
        resolution_path = output / f'{kind}-resolution-request.json'
        write_json(resolution_path, {name: request[name] for name in ('spec', 'overrides') if name in request})
        write_json(output / f'{kind}-resolved.json', runner.run('job', 'resolve', '--spec', str(resolution_path)))
        if runner.find_job(kind, request['request_id']):
            raise ValueError('run_id already has a Job; use a fresh run_id and preserve the existing execution')
        pending = (kind, request['request_id'])
        receipt = runner.run('job', 'submit', '--type', kind, '--spec', str(path))
        job_id = text_value(receipt.get('job_id'), 'submission.job_id')
        owned.append((kind, job_id))
        pending = None
        report['jobs'][kind] = job_id
        write_json(output / f'{kind}-submit.json', receipt)
        return job_id

    try:
        runner.confirm_access()
        train_job = submit('train', requests['train-request.json'])
        final = runner.wait_job(train_job, train_timeout, require_training_cleanup=True)
        write_json(output / 'train-final.json', final)
        if final.get('status') not in {'completed', 'succeeded'}:
            raise RuntimeError('Train Job failed; no Inference Job will be submitted')
        items = list(runner.pages('checkpoint', 'list', '--job-id', train_job))
        write_json(output / 'checkpoints.json', {'items': items, 'next_cursor': None})
        checkpoint = last_checkpoint(items, train_job)
        write_json(output / 'checkpoint.json', checkpoint)
        request = render_requests(config, environment, checkpoint)['inference-request.json']
        inference_job = submit('inference', request)
        service = runner.wait_inference_ready(inference_job, inference_timeout)
        write_json(output / 'inference-ready.json', {'job_id': inference_job, 'inference': service})
        if service.get('inputs', {}).get('checkpoint') != checkpoint:
            raise RuntimeError('READY service does not report the selected Checkpoint binding')
        handoff = {'job_id': inference_job, 'train_job_id': train_job, 'checkpoint': checkpoint,
                   'base_url': text_value(service.get('base_url'), 'inference.base_url'),
                   'model': text_value(service.get('model'), 'inference.model')}
        write_json(output / 'service.json', handoff)
        report['status'] = 'ready'
        report['service'] = handoff
        write_json(output / 'report.json', report)
        return handoff
    except BaseException as error:
        errors: list[str] = []
        if isinstance(error, ElCommandError):
            error_path = output / 'cli-error.json'
            try:
                write_json(error_path, {'exception_type': type(error).__name__, 'message': str(error),
                                        'code': error.code, 'http_status': error.status_code, 'stderr': error.stderr})
                error_path.chmod(0o600)
            except OSError:
                errors.append('CLI diagnostic write failed')
        if pending:
            try:
                recovered = runner.find_job(*pending)
                if recovered:
                    owned.append((pending[0], recovered))
                else:
                    errors.append(f'{pending[0]} submission outcome unresolved; query the original request_id')
            except Exception:
                errors.append(f'{pending[0]} submission recovery unavailable; query the original request_id')
        for kind, job_id in reversed(owned):
            try:
                released = runner.stop_and_confirm_release(job_id, kind)
                write_json(output / f'{kind}-release.json', released)
            except Exception:
                errors.append(f'{kind} {job_id}: resource release unconfirmed')
        report['status'] = 'failed'
        report['cleanup_errors'] = errors
        write_json(output / 'report.json', report)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--environment', type=Path, default=Path(__file__).resolve().parents[1] / 'environment')
    parser.add_argument('--execute', action='store_true', help='submit paid Train/Inference Jobs; requires user authorization')
    parser.add_argument('--plan', action='store_true', help='show the workflow without platform access')
    parser.add_argument('--env', choices=['active', 'local', 'staging', 'prod'], default='active')
    parser.add_argument('--train-timeout', type=float, default=7200)
    parser.add_argument('--inference-timeout', type=float, default=2400)
    args = parser.parse_args()
    if args.plan or not args.execute:
        print(json.dumps({'steps': ['train external Dataset', 'select last published Checkpoint', 'serve LoRA'],
                          'handoff': 'service.json', 'evaluation': 'external', 'platform_writes': False}))
        return
    workflow_json = os.environ.get('RSI_WORKFLOW_JSON')
    if args.config is not None and workflow_json:
        parser.error('use either --config or RSI_WORKFLOW_JSON')
    if (args.config is None and not workflow_json) or args.output is None:
        parser.error('--execute requires --config or RSI_WORKFLOW_JSON, and --output')
    if any(not math.isfinite(timeout) or timeout <= 0 for timeout in (args.train_timeout, args.inference_timeout)):
        parser.error('timeouts must be finite and positive')
    from rsi_cookbook.cli import ElRunner, resolve_envloop_env

    config = object_value(json.loads(args.config.read_text() if args.config is not None else workflow_json or ''), 'workflow')
    render_requests(config, args.environment)
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    cli_home = args.output / '.cli-home'
    cli_home.mkdir(mode=0o700)
    env = resolve_envloop_env(args.env, cli_home=cli_home, require_prod_origin=True)
    handoff = execute(config, args.environment, args.output, ElRunner(env=env),
                      args.train_timeout, args.inference_timeout)
    print(json.dumps(handoff))


if __name__ == '__main__':
    main()
