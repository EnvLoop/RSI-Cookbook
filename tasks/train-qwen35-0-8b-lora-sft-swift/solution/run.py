"""Run unified SFT with the Swift trainer through the public EnvLoop CLI."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from uuid import uuid4

LOCAL_ENV = Path(__file__).resolve().parents[1] / 'environment'
ENV_DIR = Path(os.environ['RSI_ENV_DIR']) if 'RSI_ENV_DIR' in os.environ else LOCAL_ENV
SUCCEEDED = {'succeeded', 'completed'}
TERMINAL = SUCCEEDED | {'failed', 'cancelled'}
STEPS = 4


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def configuration(path):
    config = tomllib.loads(path.read_text(encoding='utf-8'))
    assets, model = config['assets'], config['model']
    patterns = {
        'runner': r'envloop://runners/envloop/bash@[0-9a-f]{40}',
        'recipe': r'envloop://recipes/envloop/train-sft@[0-9a-f]{64}',
        'image': r'ghcr\.io/envloop/envhub-train-infer:[\w.-]+@sha256:[0-9a-f]{64}',
    }
    for name, pattern in patterns.items():
        if not re.fullmatch(pattern, assets[name]):
            raise ValueError(f'Pin assets.{name} to a published version')
    if not re.fullmatch(r'[0-9a-f]{40}', model['revision']):
        raise ValueError('Pin model.revision to a full Hugging Face commit')
    return assets, model


def resolve_envloop_env(env_name, cli_home, base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    fields = ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID')
    if env_name != 'active':
        prefix = f'ENVLOOP_{env_name.upper()}_'
        scoped = {field: env.get(prefix + field, '') for field in fields}
        present = [field for field, value in scoped.items() if value]
        if len(present) == len(fields):
            for field, value in scoped.items():
                env['ENVLOOP_' + field] = value
        elif present:
            missing = [prefix + field for field in fields if not scoped[field]]
            raise ValueError(f'Missing {", ".join(missing)}')
        else:
            for field in fields:
                if not env.get('ENVLOOP_' + field):
                    raise ValueError(f'Missing {prefix}{field} (or generic ENVLOOP_{field})')
    else:
        for field in fields:
            if not env.get('ENVLOOP_' + field):
                raise ValueError(f'Missing ENVLOOP_{field}')
    env['ENVLOOP_HOME'] = str(cli_home)
    return env


class Workflow:
    def __init__(self, args, cli_home, assets, model):
        self.args, self.assets, self.model = args, assets, model
        self.env = resolve_envloop_env(args.env, cli_home)
        self.owner = {name: self.env['ENVLOOP_' + name.upper()] for name in ('workspace_id', 'project_id')}
        self.run_id = uuid4().hex
        self.report = {'run_id': self.run_id, 'assets': assets, 'model': model, 'environment': args.env}

    def save(self):
        write(self.args.output / 'report.json', self.report)

    def cli(self, *arguments, timeout=180):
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
            code = re.search(r'^Error: ([A-Z][A-Z0-9_]+)$', result.stderr, re.MULTILINE)
            detail = f' ({code[1]})' if code else ''
            raise RuntimeError(f'{" ".join(arguments[:2])} exited with {result.returncode}{detail}')
        if not isinstance(data, dict):
            raise RuntimeError(f'{" ".join(arguments[:2])} returned an invalid receipt')
        return data

    def pages(self, *arguments):
        cursor = ()
        while True:
            result = self.cli(*arguments, *cursor)
            yield from result['items']
            if not result.get('next_cursor'):
                return
            cursor = ('--cursor', result['next_cursor'])

    def check(self):
        if self.cli('auth', 'status', '--check')['check'] != 'access_confirmed':
            raise RuntimeError('Project API authentication failed')
        runner = self.cli('runner', 'get', self.assets['runner'])
        if (runner['status'] != 'ready' or runner.get('native_ready') is not True
                or f"envloop://runners/{runner['name']}@{runner['revision']}" != self.assets['runner']):
            raise RuntimeError('The pinned Bash Runner is unavailable')
        recipe = self.cli('recipe', 'get', self.assets['recipe'])['asset']
        if recipe['status'] != 'ready' or recipe['uri'] != self.assets['recipe']:
            raise RuntimeError('The pinned unified SFT Recipe is unavailable')

    def dataset(self):
        files = self.args.output / 'dataset'
        relative = 'train/records.jsonl'
        (files / relative).parent.mkdir(parents=True)
        raw = (ENV_DIR / 'records.jsonl').read_bytes()
        commit = subprocess.check_output(['git', '-C', str(ENV_DIR), 'rev-parse', 'HEAD'], text=True).strip()
        committed = subprocess.check_output([
            'git', '-C', str(ENV_DIR), 'show', f'{commit}:tasks/train-qwen35-0-8b-lora-sft-swift/environment/records.jsonl',
        ])
        if committed != raw:
            raise ValueError('Dataset bytes must match the Git commit')
        (files / relative).write_bytes(raw)
        checksum = hashlib.sha256(raw).hexdigest()
        manifest = self.args.output / 'dataset.json'
        write(manifest, {
            'schema': 'envloop.dataset/v1',
            'dataset': {'name': 'envloop/cookbook-swift-sft', 'version': self.run_id,
                        'type': 'record', 'format': 'openai'},
            'splits': {'train': {'path': relative}},
            'source': {'provider': 'github', 'repository': 'https://github.com/EnvLoop/RSI-Cookbook',
                       'commit': commit},
            'publication': {'private': True},
        })
        asset = self.cli('dataset', 'create', '--file', str(manifest), '--directory', str(files),
                         '--wait', '--timeout', '300', timeout=330)['asset']
        if asset['status'] != 'ready' or asset['owner'] != self.owner:
            raise RuntimeError('Expected a ready Dataset in the configured project')
        listing = self.cli('dataset', 'file', 'list', asset['uri'])['items']
        if len(listing) != 1 or (listing[0]['path'], listing[0]['sha256']) != (relative, checksum):
            raise RuntimeError('Published Dataset differs from the cookbook records')
        selection = {key: asset[key] for key in ('uri', 'manifest_sha256')}
        self.report['dataset'] = selection
        return {**selection, 'split': 'train'}

    def submit(self, dataset):
        parameters = {
            'trainer': 'swift', 'model': self.model['name'], 'model_revision': self.model['revision'],
            'swift_model_type': self.model['swift_model_type'], 'swift_template': self.model['swift_template'],
            'target_modules': self.model['target_modules'],
            'image': self.assets['image'], 'max_steps': STEPS, 'max_length': 256,
            'lora_rank': 8, 'lora_alpha': 16, 'timeout_seconds': 1800, 'max_retries': 0,
        }
        spec = {
            'schema': 'envloop.job/v2', 'type': 'train', 'name': 'cookbook-swift-sft',
            'runner': self.assets['runner'].removeprefix('envloop://runners/'),
            'recipe': self.assets['recipe'].removeprefix('envloop://recipes/'),
            'inputs': {'train_dataset': dataset}, 'params': parameters,
            'resources': {'gpus': 1, 'gpu_type': self.args.gpu_type}, 'repeat': 1,
            'outputs': {'model': 'envloop/cookbook-swift-sft', 'revision': self.run_id},
            'budget': {'max_cost_usd': self.args.max_cost_usd},
        }
        path = self.args.output / 'request.json'
        write(path, {'spec': spec})
        resolved = self.cli('job', 'resolve', '--spec', str(path))['spec']
        if (resolved['resources']['gpus'] != 1
                or resolved['resources']['gpu_type'] != self.args.gpu_type
                or any(resolved['params'].get(name) != value for name, value in parameters.items())):
            raise RuntimeError('Resolved training parameters differ from the Swift candidate')
        request_id = f'cookbook-swift-{self.run_id}'
        write(path, {'request_id': request_id, 'spec': spec})
        self.report['request_id'] = request_id
        self.save()
        self.report['job_id'] = self.cli('job', 'submit', '--type', 'train', '--spec', str(path))['job_id']
        self.save()

    def wait(self, job_id, seconds, *, release=False):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            job = self.cli('job', 'get', job_id, timeout=30)
            if job['status'] in TERMINAL and (
                not release or (job.get('training') or {}).get('cleanup_confirmed') is True
            ):
                return job
            time.sleep(5)
        raise TimeoutError(f'Job {job_id} did not reach the expected state')

    def verify(self, job_id):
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
        metrics_name = 'native-metrics.jsonl'
        trial_id = trial['trial_id']
        record, = (item for item in self.pages('trial', 'artifact', 'list', trial_id)
                   if item['name'] == metrics_name and item['upload_state'] == 'uploaded')
        ref = record['artifact_ref']
        file, = (item for item in self.pages('trial', 'artifact', 'file', 'list', ref)
                 if item['path'] == metrics_name)
        artifacts = self.args.output / 'artifacts'
        artifacts.mkdir()
        metrics = artifacts / metrics_name
        self.cli('trial', 'artifact', 'download', '--ref', ref, '--file-id', file['file_id'],
                 '--output', str(metrics), timeout=330)
        raw = metrics.read_bytes()
        if hashlib.sha256(raw).hexdigest() != file['sha256']:
            raise RuntimeError('Optimizer metrics download verification failed')
        observations = [json.loads(line) for line in raw.splitlines()]
        if ([row['step'] for row in observations] != list(range(1, STEPS + 1))
                or not all(math.isfinite(row['data']['loss']) for row in observations)):
            raise RuntimeError('Expected one finite loss per optimizer step')
        self.report.update(checkpoint=checkpoint['uri'], trial_id=trial_id, observations=observations)

    def release(self):
        request_id = self.report.get('request_id')
        if request_id is None:
            return
        job_id = self.report.get('job_id')
        if job_id is None:
            jobs = [job for job in self.pages('job', 'list', '--type', 'train')
                    if job.get('request_id') == request_id]
            if len(jobs) != 1:
                raise RuntimeError(f'Check submission and release for request {request_id}')
            job_id = jobs[0]['job_id']
            self.report['job_id'] = job_id
        if self.cli('job', 'get', job_id)['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        self.wait(job_id, 600, release=True)
        self.report['cleanup_confirmed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=('active', 'local', 'staging', 'prod'), default='local')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/swift-sft'))
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--plan', action='store_true')
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--max-cost-usd', type=float, default=10)
    parser.add_argument('--gpu-type', choices=('H100', 'H200'), default='H100',
                        help='GPU architecture supported by the pinned Swift kernel image')
    args = parser.parse_args()
    if args.plan:
        raw = (ENV_DIR / 'records.jsonl').read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        print(json.dumps({'recipe': 'envloop/train-sft', 'trainer': 'swift',
                          'model': 'Qwen/Qwen3.5-0.8B', 'gpus': 1, 'gpu_type': args.gpu_type, 'steps': STEPS,
                          'records': len(records), 'sha256': hashlib.sha256(raw).hexdigest()}))
        return 0
    if not args.config:
        parser.error('--config is required for --check and --confirm-paid')
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error('--max-cost-usd must be finite and positive')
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
                if workflow.wait(job_id, 2400)['status'] not in SUCCEEDED:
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
