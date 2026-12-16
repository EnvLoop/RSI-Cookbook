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
from statistics import mean
from uuid import uuid4

from data import (MAX_CONTEXT, SEED, SOURCE_PIN, SOURCE_SHA, SOURCE_URI, action_score, digest,
                  json_bytes, load_cases, messages, native_training_dataset, parse_action, training_dataset)

HERE = Path(__file__).resolve().parent
ENV_DIR = Path(os.environ['RSI_ENV_DIR']) if 'RSI_ENV_DIR' in os.environ else HERE.parent / 'environment'
MODEL = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
TERMINAL = {'completed', 'succeeded', 'stopped', 'failed', 'cancelled', 'canceled'}
DECODING = {'temperature': 0, 'max_tokens': 128, 'chat_template_kwargs': {'enable_thinking': False}}
TRAIN_TIMEOUT_SECONDS = 5400


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


class CLIError(RuntimeError):
    def __init__(self, command, stderr):
        match = re.search(r'^Error: ([A-Z0-9_]+)', stderr, re.MULTILINE)
        self.code = match[1] if match else 'CLI_FAILED'
        super().__init__(f"{' '.join(command[:2])} failed ({self.code})")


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
    if env_name == 'prod' and env['ENVLOOP_BASE_URL'].rstrip('/') != 'https://api.envloop.ai':
        raise ValueError('Expected the production API origin')
    env['ENVLOOP_HOME'] = str(cli_home)
    return env


class Cookbook:
    def __init__(self, args, cli_home):
        self.args = args
        self.out = args.output
        self.native = args.native_train_recipe is not None
        self.refs = tomllib.loads((ENV_DIR / 'assets.toml').read_text(encoding='utf-8'))['assets']
        if self.native:
            self.refs['train'] = args.native_train_recipe
        self.env = resolve_envloop_env(args.env, cli_home)
        self.owner = {key: self.env['ENVLOOP_' + key.upper()] for key in ('workspace_id', 'project_id')}
        self.report = {'status': 'running', 'run_id': uuid4().hex, 'environment': args.env, 'jobs': {},
                       'assets': self.refs, 'model': MODEL, 'model_revision': REVISION, 'trainer': 'swift',
                       'source': {'uri': SOURCE_URI, 'manifest_sha256': SOURCE_PIN, 'archive_sha256': SOURCE_SHA},
                       'max_cost_usd': args.max_cost_usd, 'target_gain': args.min_gain, 'training_steps': args.steps,
                       'decoding': None if self.native else DECODING}

    def save(self):
        write_json(self.out / 'report.json', self.report)

    def cli(self, *command, timeout=150, read=False, terminal=False):
        for attempt in range(3 if read else 1):
            try:
                result = subprocess.run([self.args.cli, *command, '--json'], env=self.env, capture_output=True,
                                        text=True, timeout=timeout, stdin=subprocess.DEVNULL)
                if result.returncode:
                    if terminal and result.stdout.lstrip().startswith('{'):
                        job = json.loads(result.stdout)
                        if job.get('job_id') == command[2] and job.get('status') in TERMINAL:
                            return job
                    raise CLIError(command, result.stderr)
                return json.loads(result.stdout)
            except (CLIError, subprocess.TimeoutExpired) as error:
                code = getattr(error, 'code', 'REQUEST_TIMEOUT')
                if not read or attempt == 2 or code not in {'NETWORK_ERROR', 'UPSTREAM_TIMEOUT', 'REQUEST_TIMEOUT',
                                                           'SOURCE_UNAVAILABLE', 'RESPONSE_INTERRUPTED'}:
                    raise
                time.sleep(3 * (attempt + 1))

    def preflight(self):
        scope = self.cli('auth', 'status', '--check', read=True)
        effective = scope.get('scope') or scope.get('effective') or {}
        if scope['check'] != 'access_confirmed' or any(effective.get(key) != value for key, value in self.owner.items()):
            raise RuntimeError('Authentication scope differs from the selected project')
        asset = self.cli('dataset', 'get', SOURCE_URI, read=True)['asset']
        if asset['owner'] != self.owner or asset['manifest_sha256'] != SOURCE_PIN or asset['status'] != 'ready':
            raise RuntimeError('The selected project needs the pinned CaxWorld source Dataset')
        runner = self.cli('runner', 'get', self.refs['runner'], read=True)
        if runner['status'] != 'ready' or f"{runner['name']}@{runner['revision']}" != self.refs['runner']:
            raise RuntimeError('Pinned Bash Runner is unavailable')
        for kind in (('train',) if self.native else ('train', 'inference')):
            uri = 'envloop://recipes/' + self.refs[kind]
            recipe = self.cli('recipe', 'get', uri, read=True)['asset']
            if recipe['status'] != 'ready' or recipe['uri'] != uri:
                raise RuntimeError(f'Pinned {kind} Recipe is unavailable')

    def source(self):
        if self.args.source:
            return self.args.source
        files = self.cli('dataset', 'file', 'list', SOURCE_URI, read=True)['items']
        bundle, = [item for item in files if item.get('sha256') == SOURCE_SHA]
        directory = self.out / 'source'
        self.cli('dataset', 'download', SOURCE_URI, '--file-id', bundle['file_id'], '--output', str(directory), timeout=480)
        candidates = [directory] if directory.is_file() else list(directory.rglob('bundle.tar'))
        archive, = candidates
        return archive

    def dataset(self, cases=None):
        directory = self.out / 'dataset'
        source_commit = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(HERE), 'status', '--porcelain', '--', 'data.py'], text=True)
        if dirty:
            raise RuntimeError('Commit data.py before publishing its derived training Dataset')
        if self.native:
            manifest, stats = native_training_dataset(self.source(), directory, source_commit)
            self.report.update(stats)
        else:
            manifest = training_dataset(cases, directory, source_commit)
        manifest_path = write_json(directory / 'manifest.json', manifest)
        identity = manifest['dataset']
        uri = f"envloop://datasets/{identity['namespace']}/{identity['name']}@{identity['version']}"
        try:
            asset = self.cli('dataset', 'get', uri, read=True)['asset']
        except CLIError as error:
            if error.code not in {'ASSET_NOT_FOUND', 'RESOURCE_NOT_FOUND'}:
                raise
            asset = self.cli('dataset', 'create', '--file', str(manifest_path), '--directory', str(directory / 'files'),
                             '--wait', '--timeout', '420', timeout=450)['asset']
        items = self.cli('dataset', 'file', 'list', uri, read=True)['items']
        if (asset['owner'] != self.owner or asset['visibility'] != 'private' or asset['status'] != 'ready'
                or [item['sha256'] for item in items] != [manifest['files'][0]['sha256']]):
            raise RuntimeError('Published training Dataset differs from the prepared bytes or project')
        dataset = {'uri': uri, 'manifest_sha256': asset['manifest_sha256'], 'config': 'default', 'split': 'train'}
        self.report['dataset'] = dataset | {'records_sha256': items[0]['sha256']}
        self.save()
        return dataset

    def submit(self, role, kind, **fields):
        spec = {'schema': 'envloop.job/v2', 'type': kind, 'name': 'caxworld-swift-' + role,
                'runner': self.refs['runner'], 'recipe': self.refs[kind],
                'resources': {'gpu_type': self.args.gpu, 'gpus': 1, 'cpus': 8, 'memory_mb': 65536,
                              'storage_mb': 153600, 'shm_mb': 16384}, **fields}
        resolve_path = write_json(self.out / f'{role}-resolve-request.json', {'spec': spec})
        resolved = self.cli('job', 'resolve', '--spec', str(resolve_path), read=True)
        params = resolved['spec']['params']
        revision_key = 'model_revision' if kind == 'train' else 'revision'
        if (resolved['runner']['uri'] != 'envloop://runners/' + self.refs['runner']
                or resolved['recipe']['uri'] != 'envloop://recipes/' + self.refs[kind]
                or (params['model'], params[revision_key]) != (MODEL, REVISION)
                or (kind == 'train' and params['trainer'] != 'swift')):
            raise RuntimeError(f'Resolved {role} configuration differs from the pinned workflow')
        write_json(self.out / f'{role}-resolved.json', resolved)
        request_id = uuid4().hex
        request = write_json(self.out / f'{role}-request.json', {'spec': spec, 'request_id': request_id})
        entry = {'type': kind, 'request_id': request_id}
        self.report['jobs'][role] = entry
        self.save()
        try:
            entry['job_id'] = self.cli('job', 'submit', '--type', kind, '--spec', str(request))['job_id']
        except CLIError as error:
            if error.code in {'INVALID_BUDGET', 'BUDGET_BELOW_TRIAL_COST', 'INSUFFICIENT_BALANCE', 'BILLING_INSUFFICIENT_BALANCE'}:
                entry['rejected'] = error.code
            raise
        finally:
            self.save()
        print('SUBMITTED', role, entry['job_id'], flush=True)
        return entry['job_id']

    def observe(self, job_id):
        return self.cli('job', 'get', job_id, read=True, terminal=True)

    def cost(self, role, job):
        cost = float((job['inference'].get('estimated_cost') or {}).get('total_usd') or 0)
        previous_cost = self.report['jobs']['base']['cost_usd'] if role == 'base-resume' else 0
        if not math.isfinite(cost) or cost < 0 or cost + previous_cost >= self.args.max_cost_usd / 4:
            raise RuntimeError('Inference reached its observed cost stop threshold')

    def wait(self, role, job_id):
        deadline = time.monotonic() + (TRAIN_TIMEOUT_SECONDS + 600 if role == 'train' else 1800)
        previous = None
        while time.monotonic() < deadline:
            job = self.observe(job_id)
            detail = job.get('inference') or job.get('training') or {}
            state = (job['status'], detail.get('service_status') or detail.get('state'))
            if state != previous:
                print('STATE', role, *state, flush=True)
                previous = state
            if job['status'] in TERMINAL:
                if role == 'train' and job['status'] in {'completed', 'succeeded'}:
                    return job
                write_json(self.out / f'{role}-terminal.json', job)
                raise RuntimeError(f'{role} ended in {state}')
            if role != 'train':
                self.cost(role, job)
                if state[1] == 'READY':
                    return job
            time.sleep(12)
        raise TimeoutError(f'{role} did not become usable before its deadline')

    def release(self, role):
        entry = self.report['jobs'][role]
        if entry.get('released') or entry.get('rejected'):
            return
        if 'job_id' not in entry:
            items = self.cli('job', 'list', '--type', entry['type'], '--limit', '100', read=True)['items']
            match, = [job for job in items if job.get('request_id') == entry['request_id']]
            entry['job_id'] = match['job_id']
            self.save()
        job_id = entry['job_id']
        if self.observe(job_id)['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            job = self.observe(job_id)
            if inference := job.get('inference'):
                replicas = inference.get('replicas') or {}
                released = (inference.get('cleanup_confirmed') is True and inference['service_status'] == 'DELETED'
                            and replicas.get('active') == replicas.get('ready') == 0)
                cost = inference.get('estimated_cost') or {}
            else:
                released = (job.get('training') or {}).get('cleanup_confirmed') is True
                cost = job.get('cost') or {}
            if job['status'] in TERMINAL and released and cost.get('complete') is True:
                entry.update(released=True, cost_usd=float(cost['total_usd']))
                write_json(self.out / f'{role}-release.json', job)
                self.save()
                print('RELEASED', role, entry['cost_usd'], flush=True)
                return
            time.sleep(12)
        raise TimeoutError(f'{role} cleanup or cost settlement remains unconfirmed')

    def evaluate(self, role, cases, checkpoint=None, previous_answers=()):
        job_id = self.submit(role, 'inference', inputs={'checkpoint': checkpoint} if checkpoint else {},
                             params={'max_model_len': MAX_CONTEXT}, scaling={'min_replicas': 1, 'max_replicas': 1})
        model_alias = self.wait(role, job_id)['inference']['model']
        answers = list(previous_answers)
        for case in cases[len(answers):]:
            self.cost(role, self.observe(job_id))
            image = {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + case['image']}}
            payload = {'model': model_alias, 'messages': messages(case, image), **DECODING}
            if len(json_bytes(payload)) > 1024 * 1024:
                raise ValueError('Inference payload exceeds the public chat body limit')
            request = write_json(self.out / f'{role}-chat.json', payload)
            response = self.cli('job', 'chat', job_id, '--spec', str(request), '--timeout-seconds', '120',
                                timeout=140, read=True)
            choice = response['choices'][0]
            answer = choice['message'].get('content')
            if response['usage']['prompt_tokens'] <= 0:
                raise RuntimeError(f'Missing inference usage for {case["id"]}')
            score = action_score(parse_action(answer), case['target'], case['width'], case['height'])
            answers.append({'id': case['id'], 'task': case['task'], 'answer': answer, 'target': case['target'],
                            'result': score, 'usage': response['usage'], 'finish_reason': choice['finish_reason']})
            answer_role = 'base' if role == 'base-resume' else role
            write_json(self.out / f'{answer_role}-answers.json', answers)
            if len(answers) % 8 == 0 or len(answers) == len(cases):
                print('ANSWERS', role, len(answers), len(cases), mean(item['result']['action'] for item in answers), flush=True)
        self.release(role)
        return answers

    def reuse_base(self, path, cases):
        previous = json.loads((path / 'report.json').read_text())
        for field in ('environment', 'assets', 'model', 'model_revision', 'source', 'decoding', 'eval_sha256'):
            if previous[field] != self.report[field]:
                raise ValueError(f'Previous Base run differs in {field}')
        entries = {'base': self.verify_base_job(previous['jobs']['base'])}
        if 'base-resume' in previous['jobs']:
            entries['base-resume'] = self.verify_base_job(previous['jobs']['base-resume'])
        if sum(entry['cost_usd'] for entry in entries.values()) >= self.args.max_cost_usd / 4:
            raise ValueError('Previous Base cost exceeds the current Base allocation')
        answers = json.loads((path / 'base-answers.json').read_text())
        if not 0 < len(answers) <= len(cases) or ('base-resume' in entries and len(answers) != len(cases)):
            raise ValueError('Previous Base run has an invalid number of answers')
        for case, answer in zip(cases[:len(answers)], answers, strict=True):
            score = action_score(parse_action(answer['answer']), case['target'], case['width'], case['height'])
            if (answer['id'], answer['task'], answer['target'], answer['result']) != (case['id'], case['task'], case['target'], score):
                raise ValueError('Previous Base answer differs from the fixed evaluation')
        self.report['jobs'].update(entries)
        write_json(self.out / 'base-answers.json', answers)
        self.report['reused_base_run'] = previous['run_id']
        self.save()
        if len(answers) < len(cases):
            return self.evaluate('base-resume', cases, previous_answers=answers)
        return answers

    def verify_base_job(self, entry):
        job = self.observe(entry['job_id'])
        inference = job['inference']
        replicas = inference.get('replicas') or {}
        cost = inference.get('estimated_cost') or {}
        if (job['type'] != 'inference' or job['request_id'] != entry['request_id'] or job['status'] not in TERMINAL
                or any(job.get(key) != value for key, value in self.owner.items()) or inference['inputs']
                or inference['model_identity'] != {'model': MODEL, 'revision': REVISION}
                or inference['recipe']['uri'] != 'envloop://recipes/' + self.refs['inference']
                or inference['service_status'] != 'DELETED' or not inference['cleanup_confirmed']
                or replicas.get('active') != 0 or replicas.get('ready') != 0 or cost.get('complete') is not True):
            raise ValueError('Previous Base Job differs from the pinned model or cleanup is unconfirmed')
        prior_cost = float(cost['total_usd'])
        if not math.isfinite(prior_cost) or prior_cost < 0:
            raise ValueError('Previous Base Job has an invalid settled cost')
        return dict(entry, released=True, cost_usd=prior_cost)

    def train(self, dataset):
        native = self.native
        job_id = self.submit('train', 'train', inputs={'train_dataset': dataset}, repeat=1,
                             budget={'max_cost_usd': self.args.max_cost_usd if native else self.args.max_cost_usd / 2},
                             outputs={'model': 'cookbook/caxworld-qwen38-27b-swift-' + ('trace-lora' if native else 'lora'),
                                      'revision': self.report['run_id']},
                             params={'trainer': 'swift', 'swift_model_type': 'qwen3_5', 'swift_template': 'qwen3_8',
                                     'model': MODEL, 'model_revision': REVISION, 'seed': SEED,
                                     'max_steps': self.args.steps, 'max_length': self.args.native_max_length if native else MAX_CONTEXT,
                                     **({'swift_tool_traces': True} if native else {}), 'lora_rank': 16,
                                     'target_modules': ['q_proj', 'v_proj'], 'lora_alpha': 32,
                                     'gradient_checkpointing': True, 'lr_scheduler': 'cosine', 'warmup_ratio': 0.05,
                                     'learning_rate': 0.0002, 'timeout_seconds': TRAIN_TIMEOUT_SECONDS, 'max_retries': 0})
        job = self.wait('train', job_id)
        self.release('train')
        trial, = job['training']['trials']
        checkpoint, = trial['result']['checkpoints']
        published = checkpoint['published']
        asset = self.cli('checkpoint', 'get', published['uri'], read=True)['asset']
        producer = asset['details']['manifest']['producer']
        if (asset['status'] != 'ready' or asset['owner'] != self.owner or asset['visibility'] != 'private'
                or asset['manifest_sha256'] != published['manifest_sha256'] or producer['job_id'] != job_id
                or producer['trial_id'] != trial['trial_id']):
            raise RuntimeError('Checkpoint producer or digest differs from the successful Train Trial')
        artifacts = self.out / 'train-artifacts'
        self.cli('trial', 'artifact', 'download', trial['trial_id'], '--output', str(artifacts), timeout=420)
        completion_path, = artifacts.rglob('completion.json')
        metrics_path, = artifacts.rglob('native-metrics.jsonl')
        completion = json.loads(completion_path.read_text())
        if (not completion.get('swift_version') or completion['step'] != self.args.steps
                or (completion['model'], completion['model_revision']) != (MODEL, REVISION)):
            raise RuntimeError('Swift completion receipt differs from the submitted training')
        native = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        losses = [row['data']['loss'] for row in native]
        if [row['step'] for row in native] != list(range(1, self.args.steps + 1)) or not all(map(math.isfinite, losses)):
            raise RuntimeError('Expected finite Swift loss for each configured step')
        self.report['training'] = completion | {'first_loss': losses[0], 'final_loss': losses[-1]}
        self.report['checkpoint'] = {key: asset[key] for key in ('uri', 'manifest_sha256')}
        self.save()
        return self.report['checkpoint']


def paired_scores(base, lora):
    pairs = []
    for before, after in zip(base, lora, strict=True):
        if (before['id'], before['task'], before['target']) != (after['id'], after['task'], after['target']):
            raise ValueError('Base and LoRA evaluated different cases')
        pairs.append({'id': before['id'], 'task': before['task'], 'base': before['result'], 'lora': after['result']})
    tasks = {item['task'] for item in pairs}
    by_task = {task: {role: {metric: mean(item[role][metric] for item in pairs if item['task'] == task)
                            for metric in ('action', 'command', 'exact', 'valid_json')}
                      for role in ('base', 'lora')} for task in sorted(tasks)}
    summary = {role: {metric: mean(scores[role][metric] for scores in by_task.values())
                      for metric in ('action', 'command', 'exact', 'valid_json')} for role in ('base', 'lora')}
    return summary | {'delta': summary['lora']['action'] - summary['base']['action'], 'by_task': by_task, 'pairs': pairs}


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate a Swift LoRA on CaxWorld desktop actions')
    parser.add_argument('--env', choices=('active', 'prod', 'staging', 'local'), default='prod')
    parser.add_argument('--source', type=Path, help='Use a local copy of the pinned bundle')
    parser.add_argument('--prepare-native', action='store_true', help='Prepare original tool traces locally')
    parser.add_argument('--native-train-recipe', help='Run native tool-trace LoRA with a newly published immutable Recipe')
    parser.add_argument('--native-max-length', type=int, default=65536)
    parser.add_argument('--reuse-base', type=Path, help='Reuse a released Base evaluation or complete its original Job')
    parser.add_argument('--plan', action='store_true', help='Print offline workflow configuration without calling APIs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    parser.add_argument('--gpu', default='H200')
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--eval-per-task', type=int, default=24)
    parser.add_argument('--min-gain', type=float, default=0.01)
    parser.add_argument('--max-cost-usd', type=float, default=44)
    parser.add_argument('--confirm-paid', action='store_true')
    args = parser.parse_args()
    if args.plan:
        refs = tomllib.loads((ENV_DIR / 'assets.toml').read_text(encoding='utf-8'))['assets']
        print(json.dumps({
            'task': 'envloop/train-qwen38-27b-caxworld-lora-sft-swift-vllm',
            'model': MODEL,
            'model_revision': REVISION,
            'source_uri': SOURCE_URI,
            'assets': refs,
            'gpu': args.gpu,
            'steps': args.steps,
            'max_cost_usd': args.max_cost_usd,
        }, indent=2))
        return 0
    if args.output is None:
        parser.error('--output is required unless --plan is set')
    os.umask(0o077)
    args.output = args.output.resolve()
    if args.prepare_native:
        if args.source is None or args.native_train_recipe or args.reuse_base or args.confirm_paid:
            parser.error('--prepare-native requires only a local --source and --output')
        source_commit = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
        manifest, stats = native_training_dataset(args.source, args.output, source_commit)
        write_json(args.output / 'manifest.json', manifest)
        write_json(args.output / 'preparation.json', stats)
        print(json.dumps(stats))
        return 0
    if args.native_train_recipe and (args.reuse_base or not re.fullmatch(r'envloop/train-sft@[0-9a-f]{64}', args.native_train_recipe)
                                     or not 65536 <= args.native_max_length <= 262144):
        parser.error('Native training needs a fixed envloop/train-sft revision and a context of 65536–262144')
    if not args.confirm_paid or not 1 <= args.max_cost_usd <= 50:
        parser.error('Confirm the paid run and set a budget from $1 to $50')
    if not 2 <= args.steps <= 1000 or not 1 <= args.eval_per_task <= 74 or not 0 < args.min_gain <= 1:
        parser.error('Choose valid training steps, evaluation count and positive gain threshold')
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='caxworld-envloop-') as cli_home:
        cookbook = Cookbook(args, cli_home)
        cookbook.save()
        try:
            cookbook.preflight()
            if args.native_train_recipe:
                cookbook.train(cookbook.dataset())
                cookbook.report.update(status='trained', evaluation='pending_external_benchmark')
            else:
                train, heldout = load_cases(cookbook.source(), args.eval_per_task)
                cookbook.report.update(train_rows=len(train), eval_rows=len(heldout),
                                       eval_sha256=digest(json_bytes(heldout)))
                cookbook.save()
                dataset = cookbook.dataset(train)
                base = cookbook.reuse_base(args.reuse_base, heldout) if args.reuse_base else cookbook.evaluate('base', heldout)
                checkpoint = cookbook.train(dataset)
                lora = cookbook.evaluate('lora', heldout, checkpoint)
                scores = paired_scores(base, lora)
                write_json(args.output / 'paired-scores.json', scores)
                cookbook.report.update(scores={key: scores[key] for key in ('base', 'lora', 'delta', 'by_task')},
                                       status='passed' if scores['delta'] >= args.min_gain else 'target_missed')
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
        successful_status = 'trained' if cookbook.native else 'passed'
        return 0 if cookbook.report['status'] == successful_status and not cookbook.report.get('cleanup_errors') else 1


if __name__ == '__main__':
    raise SystemExit(main())
