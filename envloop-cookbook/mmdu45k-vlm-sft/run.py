import argparse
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

from data import (
    CHAT_BODY_LIMIT,
    REVISION,
    check_source,
    load_benchmark,
    paired_scores,
    prepare_train,
    word_f1,
)

MODEL = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
TERMINAL = {'cancelled', 'canceled', 'completed', 'succeeded', 'failed', 'stopped'}
SUCCEEDED = {'completed', 'succeeded'}
HERE = Path(__file__).resolve().parent
DECODING = {'temperature': 0, 'max_tokens': 768, 'chat_template_kwargs': {'enable_thinking': False}}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


def write_request(path, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
    if len(raw) > CHAT_BODY_LIMIT:
        raise ValueError('Inference request exceeds the 1 MiB body limit')
    path.write_bytes(raw)
    return path


class CLIError(RuntimeError):
    def __init__(self, command, stderr):
        match = re.search(r'^Error: ([A-Z0-9_]+)', stderr, re.MULTILINE)
        self.code = match[1] if match else 'CLI_FAILED'
        super().__init__(f'{command[0]} {command[1]} failed ({self.code})')


class Cookbook:
    def __init__(self, args, cli_home):
        self.args = args
        self.out = args.output.resolve()
        self.refs = tomllib.loads(args.config.read_text())['assets']
        for kind, ref in self.refs.items():
            digits = 40 if kind == 'runner' else 64
            if not re.fullmatch(rf'[^/\s@]+/[^/\s@]+@[0-9a-f]{{{digits}}}', ref):
                raise ValueError(f'Expected an immutable asset pin for {kind}')
        self.env = dict(os.environ, ENVLOOP_HOME=cli_home)
        prefix = f'ENVLOOP_{args.env.upper()}_'
        for field in ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID'):
            key = 'ENVLOOP_' + field
            value = self.env.get(prefix + field) or self.env.get(key)
            if not value:
                raise ValueError(f'Missing {prefix + field}')
            self.env[key] = value
        if args.env == 'prod' and self.env['ENVLOOP_BASE_URL'].rstrip('/') != 'https://api.envloop.ai':
            raise ValueError('Expected the production API origin')
        self.owner = {field: self.env['ENVLOOP_' + field.upper()] for field in ('workspace_id', 'project_id')}
        self.report = {
            'status': 'running', 'run_id': uuid4().hex, 'jobs': {}, 'assets': self.refs,
            'model': MODEL, 'model_revision': MODEL_REVISION,
            'dataset_revision': REVISION, 'training_rows': args.train_rows, 'training_steps': args.steps,
            'target_gain': args.min_gain, 'max_cost_usd': args.max_cost_usd,
            'environment': args.env, 'decoding': DECODING,
        }

    def save(self):
        write_json(self.out / 'report.json', self.report)

    def cli(self, *command, timeout=150, read=False, terminal=False):
        for attempt in range(3 if read else 1):
            try:
                response = subprocess.run([self.args.cli, *command, '--json'], env=self.env, capture_output=True,
                                          text=True, check=False, timeout=timeout, stdin=subprocess.DEVNULL)
                if response.returncode:
                    if terminal and response.stdout.lstrip().startswith('{'):
                        receipt = json.loads(response.stdout)
                        if receipt.get('status') in TERMINAL and receipt.get('job_id') == command[2]:
                            return receipt
                    raise CLIError(command, response.stderr)
                return json.loads(response.stdout)
            except (CLIError, subprocess.TimeoutExpired) as error:
                code = getattr(error, 'code', 'REQUEST_TIMEOUT')
                if not read or attempt == 2 or code not in {
                    'NETWORK_ERROR', 'SOURCE_UNAVAILABLE', 'RESPONSE_INTERRUPTED', 'REQUEST_TIMEOUT',
                }:
                    raise
                time.sleep(4 * (attempt + 1))

    def preflight(self):
        scope = self.cli('auth', 'status', '--check', read=True)
        effective = scope.get('scope') or scope.get('effective') or {}
        if scope['check'] != 'access_confirmed' or any(effective.get(key) != value for key, value in self.owner.items()):
            raise RuntimeError('Authentication scope differs from the selected project')
        runner = self.cli('runner', 'get', self.refs['runner'], read=True)
        if runner['status'] != 'ready' or f"{runner['name']}@{runner['revision']}" != self.refs['runner']:
            raise RuntimeError('Pinned Bash Runner is unavailable')
        for kind in ('train', 'inference'):
            uri = 'envloop://recipes/' + self.refs[kind]
            recipe = self.cli('recipe', 'get', uri, read=True)['asset']
            if recipe['status'] != 'ready' or recipe['uri'] != uri:
                raise RuntimeError(f'Pinned {kind} Recipe is unavailable')

    def dataset(self, excluded):
        directory = self.out / 'dataset'
        manifest = prepare_train(self.args.source, directory, excluded, self.args.train_rows)
        manifest_path = write_json(directory / 'manifest.json', manifest)
        result = self.cli('dataset', 'create', '--file', str(manifest_path), '--directory', str(directory / 'files'),
                          '--wait', '--timeout', '420', timeout=450)['asset']
        if result['status'] != 'ready' or result['visibility'] != 'private' or result['owner'] != self.owner:
            raise RuntimeError('Expected the private training Dataset in the selected project')
        files = self.cli('dataset', 'file', 'list', result['uri'], read=True)['items']
        if len(files) != 1 or files[0]['sha256'] != manifest['files'][0]['sha256']:
            raise RuntimeError('Published training bytes differ from the prepared Dataset')
        dataset = {key: result[key] for key in ('uri', 'manifest_sha256')} | {'config': 'default', 'split': 'train'}
        self.report['dataset'] = dataset | {'records_sha256': files[0]['sha256']}
        self.save()
        return dataset

    def submit(self, role, kind, gpu, **fields):
        spec = {
            'schema': 'envloop.job/v2', 'type': kind, 'name': 'mmdu45k-' + role,
            'runner': self.refs['runner'], 'recipe': self.refs[kind],
            'resources': {'gpu_type': gpu, 'gpus': 1, 'cpus': 8, 'memory_mb': 65536,
                          'storage_mb': 153600, 'shm_mb': 16384}, **fields,
        }
        resolve_path = write_json(self.out / f'{role}-resolve-request.json', {'spec': spec})
        resolved = self.cli('job', 'resolve', '--spec', str(resolve_path), read=True)
        params = resolved['spec']['params']
        if (resolved['runner']['uri'] != 'envloop://runners/' + self.refs['runner']
                or resolved['recipe']['uri'] != 'envloop://recipes/' + self.refs[kind]):
            raise RuntimeError('Resolved Runner or Recipe differs from the cookbook pin')
        revision = params['revision' if kind == 'inference' else 'model_revision']
        if (params['model'], revision) != (MODEL, MODEL_REVISION):
            raise RuntimeError('Resolved model identity differs from the cookbook pin')
        if kind == 'train' and params.get('trainer') != 'trl':
            raise RuntimeError('Expected the TRL trainer for ordered image-text SFT')
        if kind == 'inference' and params['engine_args'].get('image_per_prompt', 0) < 9:
            raise RuntimeError('Inference Recipe must accept at least nine images for this evaluation')
        write_json(self.out / f'{role}-resolved.json', resolved)
        request_id = uuid4().hex
        path = write_json(self.out / f'{role}-request.json', {'spec': spec, 'request_id': request_id})
        entry = {'type': kind, 'request_id': request_id}
        self.report['jobs'][role] = entry
        self.save()
        try:
            entry['job_id'] = self.cli('job', 'submit', '--type', kind, '--spec', str(path))['job_id']
        except CLIError as error:
            if error.code in {'JOB_OPTION_UNSUPPORTED', 'BUDGET_BELOW_TRIAL_COST', 'INVALID_BUDGET'}:
                entry['rejected'] = error.code
                self.save()
            raise
        self.save()
        print('SUBMITTED', role, entry['job_id'], flush=True)
        return entry['job_id']

    def get_job(self, job_id):
        return self.cli('job', 'get', job_id, read=True, terminal=True)

    def check_inference_cost(self, job):
        cost = float((job['inference'].get('estimated_cost') or {}).get('total_usd') or 0)
        cap = self.args.max_cost_usd / 4
        if not math.isfinite(cost) or not 0 <= cost < cap:
            raise RuntimeError('Inference cost reached its observed stop threshold')

    def wait(self, role, job_id, timeout):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            job = self.get_job(job_id)
            detail = job.get('inference') or job.get('training') or {}
            state = (job['status'], detail.get('service_status') or detail.get('state'))
            if state != last:
                print('STATE', role, *state, flush=True)
                last = state
            if job['status'] in TERMINAL:
                if role == 'train' and job['status'] in SUCCEEDED:
                    return job
                write_json(self.out / f'{role}-terminal.json', job)
                raise RuntimeError(f'{role} ended in {state}')
            if role != 'train':
                self.check_inference_cost(job)
                if state[1] == 'READY':
                    return job
            time.sleep(15)
        raise TimeoutError(f'{role} exceeded its wait deadline')

    def release(self, role):
        entry = self.report['jobs'][role]
        if entry.get('released'):
            return
        if 'job_id' not in entry:
            jobs = self.cli('job', 'list', '--type', entry['type'], '--limit', '100', read=True)['items']
            matches = [job['job_id'] for job in jobs if job.get('request_id') == entry['request_id']]
            if not matches and entry.get('rejected'):
                return
            if len(matches) != 1:
                raise RuntimeError(f'Submission outcome unavailable for {role}')
            entry['job_id'] = matches[0]
        job_id = entry['job_id']
        if self.get_job(job_id)['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            job = self.get_job(job_id)
            inference = job.get('inference')
            if inference:
                replicas = inference.get('replicas') or {}
                complete = (inference.get('cleanup_confirmed') is True and inference['service_status'] == 'DELETED'
                            and replicas.get('active') == replicas.get('ready') == 0)
                cost = inference.get('estimated_cost') or {}
            else:
                complete = (job.get('training') or {}).get('cleanup_confirmed') is True
                cost = job.get('cost') or {}
            if job['status'] in TERMINAL and complete and cost.get('complete') is True:
                entry.update(released=True, cost_usd=float(cost['total_usd']))
                write_json(self.out / f'{role}-release.json', job)
                self.save()
                print('RELEASED', role, entry['cost_usd'], flush=True)
                return
            time.sleep(12)
        raise TimeoutError(f'{role} release or cost remains unconfirmed')

    def evaluate(self, role, cases, checkpoint=None, answers=()):
        job_id = self.submit(
            role, 'inference', self.args.infer_gpu, inputs={'checkpoint': checkpoint} if checkpoint else {},
            params={'max_model_len': 16384},
            scaling={'min_replicas': 1, 'max_replicas': 1},
        )
        return self.collect_answers(role, cases, job_id, answers)

    def collect_answers(self, role, cases, job_id, answers=()):
        inference = self.wait(role, job_id, 1800)['inference']
        alias = inference['model']
        answers = list(answers)
        deadline = time.monotonic() + 2400
        write_json(self.out / f'{role}-answers.json', answers)
        for case in cases[len(answers):]:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{role} evaluation exceeded its deadline')
            self.check_inference_cost(self.get_job(job_id))
            path = write_request(self.out / f'{role}-chat.json', {
                'model': alias, 'messages': case['messages'], **DECODING,
            })
            response = self.cli('job', 'chat', job_id, '--spec', str(path), '--timeout-seconds', '300',
                                read=True, timeout=315)
            choice = response['choices'][0]
            answer = choice['message']['content']
            if not isinstance(answer, str) or not answer.strip() or response['usage']['prompt_tokens'] <= 0:
                raise RuntimeError(f"Missing answer or usage for {role} question {case['id']}")
            record = {'id': case['id'], 'images': case['images'], 'answer': answer,
                      'usage': response['usage'], 'finish_reason': choice['finish_reason'],
                      'f1': word_f1(answer, case['reference'])}
            answers.append(record)
            write_json(self.out / f'{role}-answers.json', answers)
            print('ANSWER', role, case['id'], record['usage']['prompt_tokens'], round(record['f1'], 5), flush=True)
        self.release(role)
        return answers

    def train(self, dataset):
        job_id = self.submit(
            'train', 'train', self.args.train_gpu, inputs={'train_dataset': dataset},
            params={'trainer': 'trl', 'model': MODEL, 'model_revision': MODEL_REVISION, 'max_steps': self.args.steps,
                    'max_length': 10240, 'target_modules': ['q_proj', 'v_proj'], 'lora_rank': 16,
                    'lora_alpha': 16, 'gradient_checkpointing': True, 'lr_scheduler': 'constant',
                    'learning_rate': 0.0002, 'timeout_seconds': 2700, 'max_retries': 0},
            outputs={'model': 'cookbook/mmdu45k-qwen38-27b', 'revision': self.report['run_id']},
            repeat=1, budget={'max_cost_usd': self.args.max_cost_usd / 2},
        )
        job = self.wait('train', job_id, 3300)
        self.release('train')
        return self.verify_checkpoint(job)

    def verify_checkpoint(self, job):
        job_id = job['job_id']
        trial, = job['training']['trials']
        checkpoint, = trial['result']['checkpoints']
        uri = checkpoint['published']['uri']
        asset = self.cli('checkpoint', 'get', uri, read=True)['asset']
        producer = asset['details']['manifest']['producer']
        if (asset['status'] != 'ready' or asset['owner'] != self.owner or asset['visibility'] != 'private'
                or asset['manifest_sha256'] != checkpoint['published']['manifest_sha256']
                or producer['job_id'] != job_id or producer['trial_id'] != trial['trial_id']):
            raise RuntimeError('Checkpoint does not belong to the expected Train Trial')
        self.cli('trial', 'artifact', 'download', trial['trial_id'], '--output', str(self.out / 'train-artifacts'),
                 timeout=420)
        artifacts = self.out / 'train-artifacts'
        loss_path, = artifacts.rglob('native-metrics.jsonl')
        completion_path, = artifacts.rglob('completion.json')
        completion = json.loads(completion_path.read_text())
        if (not completion.get('trl_version') or completion['step'] != self.args.steps
                or (completion['model'], completion['model_revision']) != (MODEL, MODEL_REVISION)):
            raise RuntimeError('Training completion does not match the requested engine, model, and steps')
        native = [json.loads(line) for line in loss_path.read_text().splitlines()]
        expected_steps = list(range(1, self.args.steps + 1))
        losses = [row['data']['loss'] for row in native]
        if [row['step'] for row in native] != expected_steps or not all(map(math.isfinite, losses)):
            raise RuntimeError('Expected a finite native loss for every configured training step')
        trackio = self.cli('job', 'metrics', job_id, read=True)['loss']['per_step']
        published = {row['step']: row['loss'] for row in trackio if row.get('trial_id') == trial['trial_id']}
        if sorted(published) != expected_steps or not all(map(math.isfinite, published.values())):
            raise RuntimeError('Expected a public loss for every step of the checkpoint-producing Trial')
        write_json(self.out / 'train-metrics.json', trackio)
        self.report['training'] = {
            'trainer': 'trl', 'trl_version': completion['trl_version'], 'steps': len(losses),
            'first_loss': losses[0], 'final_loss': losses[-1], 'public_loss_count': len(published),
        }
        self.report['checkpoint'] = {key: asset[key] for key in ('uri', 'manifest_sha256')}
        self.save()
        return self.report['checkpoint']

    def reuse_training_run(self, path, cases):
        previous = json.loads((path / 'report.json').read_text())
        for field in ('environment', 'assets', 'model', 'model_revision', 'dataset_revision',
                      'training_rows', 'training_steps', 'decoding'):
            if previous[field] != self.report[field]:
                raise ValueError(f'Previous run differs in {field}')
        base = json.loads((path / 'base-answers.json').read_text())
        for case, answer in zip(cases, base, strict=True):
            if (case['id'] != answer['id'] or case['images'] != answer['images']
                    or not math.isclose(word_f1(answer['answer'], case['reference']), answer['f1'])):
                raise ValueError('Previous Base answers differ from this evaluation')
        identity = {'model': MODEL, 'revision': MODEL_REVISION}
        for role, kind in (('base', 'inference'), ('train', 'train')):
            entry = previous['jobs'][role]
            job = self.get_job(entry['job_id'])
            if (job['type'] != kind or job['request_id'] != entry['request_id']
                    or any(job.get(key) != value for key, value in self.owner.items())):
                raise ValueError(f'Previous {role} Job does not match the selected project')
            if role == 'base':
                inference = job['inference']
                if (inference['model_identity'] != identity or inference['inputs']
                        or inference['recipe']['uri'] != 'envloop://recipes/' + self.refs['inference']):
                    raise ValueError('Previous Base Job differs from the pinned Base model')
            elif job['status'] not in SUCCEEDED:
                raise ValueError('Previous Train Job did not succeed')
            if job['status'] not in TERMINAL or not entry.get('released'):
                raise ValueError(f'Previous {role} Job has not finished cleanup')
            self.report['jobs'][role] = {key: entry[key] for key in ('type', 'request_id', 'job_id')}
            self.release(role)
        self.report['dataset'] = previous['dataset']
        self.report['reused_run_id'] = previous['run_id']
        write_json(self.out / 'base-answers.json', base)
        checkpoint = self.verify_checkpoint(job)
        if checkpoint != previous['checkpoint']:
            raise ValueError('Previous Checkpoint differs from the published Train result')
        return base, checkpoint

    def reuse_lora_answers(self, path, cases, checkpoint):
        previous = json.loads((path / 'report.json').read_text())
        for field in ('environment', 'assets', 'model', 'model_revision', 'dataset_revision', 'decoding'):
            if previous[field] != self.report[field]:
                raise ValueError(f'Previous LoRA run differs in {field}')
        entry = previous['jobs']['lora']
        job = self.get_job(entry['job_id'])
        inference = job['inference']
        if (job['type'] != 'inference' or job['request_id'] != entry['request_id']
                or any(job.get(key) != value for key, value in self.owner.items())
                or inference['inputs']['checkpoint'] != checkpoint
                or inference['model_identity'] != {'model': MODEL, 'revision': MODEL_REVISION}
                or inference['recipe']['uri'] != 'envloop://recipes/' + self.refs['inference']
                or inference['service_status'] != 'DELETED' or not inference['cleanup_confirmed']):
            raise ValueError('Previous LoRA Job does not match the Checkpoint or is still active')
        answers = json.loads((path / 'lora-answers.json').read_text())
        if not 0 < len(answers) < len(cases):
            raise ValueError('Expected a partial set of previous LoRA answers')
        for case, answer in zip(cases[:len(answers)], answers, strict=True):
            if (case['id'] != answer['id'] or case['images'] != answer['images']
                    or not math.isclose(word_f1(answer['answer'], case['reference']), answer['f1'])):
                raise ValueError('Previous LoRA answers differ from this evaluation')
        self.report['prior_lora'] = {'job_id': job['job_id'], 'answer_count': len(answers),
                                     'cost_usd': float(inference['estimated_cost']['total_usd'])}
        self.save()
        return answers


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the Qwen3.8-27B MMDU cookbook')
    parser.add_argument('--env', choices=('prod', 'staging', 'local'), default='prod')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-training-run', type=Path, help='Reuse a completed Base and Train run for LoRA evaluation')
    parser.add_argument('--reuse-lora-answers', type=Path, help='Resume from partial LoRA answers from a released Job')
    parser.add_argument('--config', type=Path, default=HERE / 'assets.toml')
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    parser.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--train-rows', type=int, default=96)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--train-gpu', default='H200')
    parser.add_argument('--infer-gpu', default='A100-80GB')
    parser.add_argument('--max-cost-usd', type=float, default=20)
    parser.add_argument('--min-gain', type=float, default=0.01)
    args = parser.parse_args()
    if args.reuse_lora_answers and not args.reuse_training_run:
        parser.error('--reuse-lora-answers requires --reuse-training-run')
    if not args.confirm_paid or not 2 <= args.train_rows <= 512 or not 2 <= args.steps <= 1000:
        parser.error('Confirm the paid run and choose 2–512 train rows and 2–1000 steps')
    if not 1 <= args.max_cost_usd <= 50 or not 0 < args.min_gain <= 1:
        parser.error('Choose a budget in [1, 50] and a gain in (0, 1]')
    os.umask(0o077)
    args.source = args.source.resolve()
    check_source(args.source)
    args.output.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(prefix='mmdu-envloop-') as cli_home:
        cookbook = Cookbook(args, cli_home)
        cookbook.save()
        try:
            cookbook.preflight()
            cases, excluded = load_benchmark(args.source)
            if args.reuse_training_run:
                base, checkpoint = cookbook.reuse_training_run(args.reuse_training_run, cases)
            else:
                dataset = cookbook.dataset(excluded)
                base = cookbook.evaluate('base', cases)
                checkpoint = cookbook.train(dataset)
            previous_answers = (cookbook.reuse_lora_answers(args.reuse_lora_answers, cases, checkpoint)
                                if args.reuse_lora_answers else [])
            lora = cookbook.evaluate('lora', cases, checkpoint, previous_answers)
            scores = paired_scores(base, lora)
            scores['passed'] = scores['delta'] >= args.min_gain
            write_json(args.output / 'paired-scores.json', scores)
            cookbook.report.update(score=scores, status='passed' if scores['passed'] else 'target_missed')
        except (Exception, KeyboardInterrupt) as error:
            cookbook.report.update(status='failed', error=str(error))
            print('FAILED', error, flush=True)
        finally:
            for role in reversed(cookbook.report['jobs']):
                try:
                    cookbook.release(role)
                except Exception as error:
                    cookbook.report.setdefault('cleanup_errors', {})[role] = str(error)
            cookbook.save()
        print('RESULT', cookbook.report['status'], flush=True)
        return 0 if cookbook.report['status'] == 'passed' and not cookbook.report.get('cleanup_errors') else 1


if __name__ == '__main__':
    raise SystemExit(main())
