"""Train Ling-3.2-air on MMDU using a frozen external Swift plugin."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import tempfile
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

EXAMPLE = Path(__file__).resolve().parent
SUCCEEDED = {'succeeded', 'completed'}
TERMINAL = SUCCEEDED | {'failed', 'cancelled'}
STEPS = 32
MODEL = 'inclusionAI/Ling-3.2-air'
REVISION = 'ff099487f6f57165e6fa9386ad61fddfafc78b76'


class CLIError(RuntimeError):
    def __init__(self, arguments: tuple[str, ...], result: subprocess.CompletedProcess[str]) -> None:
        match = re.search(r'^Error: ([A-Z][A-Z0-9_]+)$', result.stderr, re.MULTILINE)
        self.code = match[1] if match else None
        detail = f' ({self.code})' if self.code else ''
        super().__init__(f'{" ".join(arguments[:2])} exited with {result.returncode}{detail}')


def write(path: Path, value: Any) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def configuration(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = tomllib.loads(path.read_text(encoding='utf-8'))
    assets, model = config['assets'], config['model']
    patterns = {
        'runner': r'envloop://runners/envloop/bash@[0-9a-f]{40}',
        'recipe': r'envloop://recipes/envloop/train-generic-sft@[0-9a-f]{64}',
        'image': r'ghcr\.io/envloop/envhub-train-infer:[\w.-]+@sha256:[0-9a-f]{64}',
    }
    for name, pattern in patterns.items():
        if not re.fullmatch(pattern, assets[name]):
            raise ValueError(f'Pin assets.{name} to a published version')
    if not re.fullmatch(r'[0-9a-f]{40}', model['revision']):
        raise ValueError('Pin model.revision to a full Hugging Face commit')
    if (model['name'], model['revision']) != (MODEL, REVISION):
        raise ValueError('This cookbook requires the frozen Ling-3.2-air snapshot')
    return assets, model


class Workflow:
    def __init__(self, args: argparse.Namespace, cli_home: str,
                 assets: dict[str, Any], model: dict[str, Any]) -> None:
        self.args, self.assets, self.model = args, assets, model
        self.env = os.environ.copy()
        for field in ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID'):
            name = f'ENVLOOP_{args.env.upper()}_{field}'
            if not self.env.get(name):
                raise ValueError(f'Missing {name}')
            self.env['ENVLOOP_' + field] = self.env[name]
        self.env['ENVLOOP_HOME'] = cli_home
        self.owner = {name: self.env['ENVLOOP_' + name.upper()] for name in ('workspace_id', 'project_id')}
        self.run_id = uuid4().hex
        self.report: dict[str, Any] = {
            'run_id': self.run_id, 'assets': assets, 'model': model, 'environment': args.env,
        }

    def save(self) -> None:
        write(self.args.output / 'report.json', self.report)

    def cli(self, *arguments: str, timeout: int = 180) -> dict[str, Any]:
        result = subprocess.run(
            [self.args.cli, *arguments, '--json'], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, env=self.env, timeout=timeout,
        )
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            data = None
        if result.returncode and not (
            arguments[:2] == ('job', 'get') and isinstance(data, dict)
            and data.get('job_id') == arguments[2] and data.get('status') in TERMINAL
        ):
            raise CLIError(arguments, result)
        if not isinstance(data, dict):
            raise RuntimeError(f'{" ".join(arguments[:2])} returned an invalid receipt')
        return data

    def pages(self, *arguments: str) -> Iterator[dict[str, Any]]:
        cursor: tuple[str, ...] = ()
        while True:
            result = self.cli(*arguments, *cursor)
            yield from result['items']
            if not result.get('next_cursor'):
                return
            cursor = ('--cursor', result['next_cursor'])

    def check(self) -> None:
        if self.cli('auth', 'status', '--check')['check'] != 'access_confirmed':
            raise RuntimeError('Project API authentication failed')
        runner = self.cli('runner', 'get', self.assets['runner'])
        if (runner['status'] != 'ready' or runner.get('native_ready') is not True
                or f"envloop://runners/{runner['name']}@{runner['revision']}" != self.assets['runner']):
            raise RuntimeError('The pinned Bash Runner is unavailable')
        recipe = self.cli('recipe', 'get', self.assets['recipe'])['asset']
        if recipe['status'] != 'ready' or recipe['uri'] != self.assets['recipe']:
            raise RuntimeError('The pinned unified SFT Recipe is unavailable')

    def dataset(self) -> dict[str, Any]:
        path = EXAMPLE.parent / 'mmdu45k-vlm-sft/data.py'
        module_spec = importlib.util.spec_from_file_location('mmdu_source', path)
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError('The sibling MMDU cookbook is required')
        data = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(data)
        data.check_source(self.args.source)
        _, excluded = data.load_benchmark(self.args.source)
        directory = self.args.output / 'dataset'
        manifest = data.prepare_train(self.args.source, directory, excluded, self.args.train_rows)
        manifest['dataset']['name'] = 'ling32-air-mmdu-sft'
        manifest_path = directory / 'manifest.json'
        write(manifest_path, manifest)
        asset = self.cli('dataset', 'create', '--file', str(manifest_path),
                         '--directory', str(directory / 'files'), '--wait', '--timeout', '420', timeout=450)['asset']
        if asset['status'] != 'ready' or asset['owner'] != self.owner or asset['visibility'] != 'private':
            raise RuntimeError('Expected a ready private Dataset in the configured project')
        listing = list(self.pages('dataset', 'file', 'list', asset['uri']))
        expected = manifest['files'][0]
        if len(listing) != 1 or (listing[0]['path'], listing[0]['sha256']) != (expected['path'], expected['sha256']):
            raise RuntimeError('Published Dataset differs from the prepared MMDU records')
        selection = {key: asset[key] for key in ('uri', 'manifest_sha256')}
        self.report['dataset'] = selection | {'records': self.args.train_rows, 'source': manifest['source'],
                                              'sha256': expected['sha256']}
        self.save()
        return selection | {'config': 'default', 'split': 'train'}

    def submit(self, dataset: dict[str, Any]) -> None:
        parameters = {
            'trainer': 'swift', 'model': self.model['name'], 'model_revision': self.model['revision'],
            'swift_model_type': self.model['swift_model_type'], 'swift_template': self.model['swift_template'],
            'target_modules': [f'model.layers.{layer}.attention.{target}'
                               for layer in range(self.model['num_hidden_layers'])
                               for target in self.model['target_modules']],
            'swift_external_plugins': ['envloop_recipe/recipes/train/sft/ling32_air.py'],
            'swift_distributed_strategy': 'ddp', 'swift_lora_dtype': 'float32',
            'trust_remote_code': True, 'gradient_checkpointing': True,
            'lr_scheduler': 'constant', 'learning_rate': 0.0002,
            'image': self.assets['image'], 'max_steps': STEPS, 'max_length': 8192,
            'lora_rank': 8, 'lora_alpha': 16, 'timeout_seconds': 7200, 'max_retries': 0,
        }
        spec = {
            'schema': 'envloop.job/v2', 'type': 'train', 'name': 'ling32-air-mmdu-sft',
            'runner': self.assets['runner'].removeprefix('envloop://runners/'),
            'recipe': self.assets['recipe'].removeprefix('envloop://recipes/'),
            'inputs': {'train_dataset': dataset}, 'params': parameters,
            'resources': {'gpus': self.args.gpus, 'gpu_type': self.args.gpu_type,
                          'cpus': 128, 'memory_mb': 524288, 'storage_mb': 716800, 'shm_mb': 65536}, 'repeat': 1,
            'outputs': {'model': 'envloop/ling32-air-mmdu-sft', 'revision': self.run_id},
            'budget': {'max_cost_usd': self.args.max_cost_usd},
        }
        path = self.args.output / 'request.json'
        write(path, {'spec': spec})
        receipt = self.cli('job', 'resolve', '--spec', str(path))
        resolved = receipt['spec']
        if (receipt['runner']['uri'] != self.assets['runner']
                or receipt['recipe']['uri'] != self.assets['recipe']
                or any(resolved['resources'].get(name) != value for name, value in spec['resources'].items())
                or any(resolved['params'].get(name) != value for name, value in parameters.items())):
            raise RuntimeError('Resolved training parameters differ from the Swift candidate')
        request_id = f'ling32-air-{self.run_id}'
        write(path, {'request_id': request_id, 'spec': spec})
        self.report['request_id'] = request_id
        self.save()
        try:
            self.report['job_id'] = self.cli('job', 'submit', '--type', 'train', '--spec', str(path))['job_id']
        except CLIError as error:
            if error.code in {'TRAINING_BILLING_REQUIRED', 'BUDGET_BELOW_TRIAL_COST',
                              'INVALID_BUDGET', 'JOB_OPTION_UNSUPPORTED'}:
                self.report['submission_rejected'] = error.code
                self.save()
            raise
        self.save()
        print('Submitted', self.report['job_id'], flush=True)

    def wait(self, job_id: str, seconds: int, *, release: bool = False) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            job = self.cli('job', 'get', job_id, timeout=30)
            if job['status'] in TERMINAL and (
                not release or (job.get('training') or {}).get('cleanup_confirmed') is True
            ):
                return job
            time.sleep(5)
        raise TimeoutError(f'Job {job_id} did not reach the expected state')

    def verify(self, job_id: str) -> None:
        checkpoints = list(self.pages('checkpoint', 'list', '--job-id', job_id))
        trials = list(self.pages('trial', 'list', '--job-id', job_id))
        if len(checkpoints) != 1 or len(trials) != 1:
            raise RuntimeError('Expected exactly one Trial and one worker Checkpoint')
        checkpoint, trial = checkpoints[0], trials[0]
        details = checkpoint['details']
        producer = details['manifest']['producer']
        if (checkpoint['status'] != 'ready' or checkpoint['owner'] != self.owner
                or details['upload_actor'] != 'worker'
                or (producer['job_id'], producer['trial_id']) != (job_id, trial['trial_id'])):
            raise RuntimeError('Checkpoint provenance does not match this run')
        download = self.cli('checkpoint', 'download', checkpoint['uri'], '--output',
                            str(self.args.output / 'checkpoint'), timeout=330)
        if download['verified'] is not True:
            raise RuntimeError('Checkpoint download verification failed')
        trial_id = trial['trial_id']
        raw = self.native_artifact(trial_id, 'native-metrics.jsonl').read_bytes()
        observations = [json.loads(line) for line in raw.splitlines()]
        if ([row['step'] for row in observations] != list(range(1, STEPS + 1))
                or not all(math.isfinite(row['data']['loss']) for row in observations)):
            raise RuntimeError('Expected one finite loss per optimizer step')
        losses = [row['data']['loss'] for row in observations]
        native = self.native_artifact(trial_id, 'native.log').read_text(encoding='utf-8')
        quantized = [json.loads(match[1]) for match in re.finditer(r'ENVLOOP_LING32_FP8 (\{[^\n]*\})', native)]
        if (sorted(row['rank'] for row in quantized) != list(range(self.args.gpus))
                or any(row['dequantize'] is not False or row['base_frozen'] is not True
                       or row['fp8_parameters'] < 100_000_000_000
                       or row['base_storage_bytes'] >= 200_000_000_000 for row in quantized)):
            raise RuntimeError('Native evidence does not show a frozen FP8 base on every rank')
        first = sum(losses[:4]) / 4
        last = sum(losses[-4:]) / 4
        self.report.update(checkpoint=checkpoint['uri'], trial_id=trial_id, observations=observations,
                           first_window_loss=first, last_window_loss=last, loss_decreased=last < first,
                           fp8_base=quantized)
        self.save()
        if last >= first:
            raise RuntimeError('The final four-step mean loss did not decrease')

    def native_artifact(self, trial_id: str, name: str) -> Path:
        record, = (item for item in self.pages('trial', 'artifact', 'list', trial_id)
                   if item['name'] == name and item['upload_state'] == 'uploaded')
        ref = record['artifact_ref']
        file, = (item for item in self.pages('trial', 'artifact', 'file', 'list', ref) if item['path'] == name)
        directory = self.args.output / 'artifacts'
        directory.mkdir(exist_ok=True)
        path = directory / name
        self.cli('trial', 'artifact', 'download', '--ref', ref, '--file-id', file['file_id'],
                 '--output', str(path), timeout=330)
        if hashlib.sha256(path.read_bytes()).hexdigest() != file['sha256']:
            raise RuntimeError(f'Native {name} download verification failed')
        return path

    def release(self) -> None:
        request_id = self.report.get('request_id')
        if request_id is None:
            return
        job_id = self.report.get('job_id')
        if job_id is None:
            jobs = [job for job in self.pages('job', 'list', '--type', 'train')
                    if job.get('request_id') == request_id]
            if not jobs and self.report.get('submission_rejected'):
                self.report['no_job_accepted'] = True
                return
            if len(jobs) != 1:
                raise RuntimeError(f'Check submission and release for request {request_id}')
            job_id = jobs[0]['job_id']
            self.report['job_id'] = job_id
        if self.cli('job', 'get', job_id)['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        self.wait(job_id, 600, release=True)
        self.report['cleanup_confirmed'] = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=('local', 'staging'), default='local')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/ling32-air-mmdu-sft'))
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--plan', action='store_true')
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--max-cost-usd', type=float, default=100)
    parser.add_argument('--gpu-type', choices=('H200',), default='H200',
                        help='GPU architecture supported by the pinned Swift kernel image')
    parser.add_argument('--gpus', type=int, choices=(4, 8), default=4)
    parser.add_argument('--source', type=Path, help='Frozen MMDU source directory from the sibling cookbook')
    parser.add_argument('--train-rows', type=int, default=32)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({'recipe': 'envloop/train-generic-sft', 'trainer': 'swift', 'model': MODEL,
                          'base_precision': 'fp8', 'compute_dtype': 'bfloat16', 'lora_dtype': 'float32',
                          'distributed_strategy': 'ddp',
                          'revision': REVISION, 'gpus': args.gpus, 'gpu_type': args.gpu_type,
                          'steps': STEPS, 'records': args.train_rows, 'max_length': 8192,
                          'source': 'laolao77/MMDU', 'acceptance': 'last four loss values mean < first four mean'}))
        return 0
    if not args.config:
        parser.error('--config is required for --check and --confirm-paid')
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error('--max-cost-usd must be finite and positive')
    if args.confirm_paid and (args.source is None or not args.source.is_dir()):
        parser.error('--source must be an existing frozen MMDU directory')
    if args.train_rows < args.gpus:
        parser.error('--train-rows must provide at least one sample per GPU')
    assets, model = configuration(args.config)
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(prefix='envloop-swift-cookbook-') as cli_home:
        workflow = Workflow(args, cli_home, assets, model)
        try:
            workflow.check()
            if args.confirm_paid:
                workflow.submit(workflow.dataset())
                job_id = workflow.report['job_id']
                if workflow.wait(job_id, 8400)['status'] not in SUCCEEDED:
                    raise RuntimeError(f'Training Job {job_id} failed')
                workflow.verify(job_id)
            workflow.report['status'] = 'passed'
        except (Exception, KeyboardInterrupt) as error:
            workflow.report.update(status='failed', error=str(error))
        finally:
            try:
                workflow.release()
            except Exception as error:
                workflow.report.update(status='failed', cleanup_error=str(error))
            workflow.save()
    print(args.output / 'report.json')
    return int(workflow.report['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
