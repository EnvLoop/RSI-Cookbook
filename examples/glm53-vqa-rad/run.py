"""Train GLM multimodal LoRA and compare independent public inference Jobs."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
MODEL = 'zai-org/GLM-5.3-Flash'
REVISION = 'eb9eb208eb0d988989d07a6a12d0fdeb5f52574a'
DATASET = 'flaviagiammarino/vqa-rad'
DATA_REVISION = 'bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9'
TERMINAL = {'completed', 'succeeded', 'failed', 'cancelled', 'canceled', 'stopped'}
TRAIN_RESOURCES = {'gpu_type': 'H200', 'gpus': 2, 'cpus': 32, 'memory_mb': 524288,
                   'storage_mb': 716800, 'shm_mb': 32768}
INFERENCE_RESOURCES = TRAIN_RESOURCES | {'gpus': 4}


def job_resources(args: argparse.Namespace, *, inference: bool = False) -> dict[str, Any]:
    return (INFERENCE_RESOURCES if inference else TRAIN_RESOURCES) | {
        'gpus': args.inference_gpus if inference else 2,
        'memory_mb': args.memory_gib * 1024, 'shm_mb': args.shm_gib * 1024}


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def image_identity(encoded: str) -> str:
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        pixels = image.convert('RGB')
        return digest(str(pixels.size).encode() + pixels.tobytes())


def request_image(encoded: str) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as source:
        if source.width * source.height > 16_000_000:
            raise ValueError('Source image exceeds the training pixel limit')
        image = source.convert('RGB')
    scale = min(1.0, math.sqrt(262144 / (image.width * image.height)))
    if scale < 1:
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                             resample=Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def load_data(directory: Path) -> tuple[dict[str, bytes], list[dict[str, Any]], dict[str, Any]]:
    report = json.loads((directory / 'preparation.json').read_text())
    if (report['dataset'] != DATASET or report['revision'] != DATA_REVISION
            or report['seed'] != 42 or report['selected_rows'] != {'train': 64, 'validation': 16}
            or report['all_test_images_excluded_from_train'] is not True
            or report['processor_preflight'] is not True or report['max_length'] != 4096
            or report['max_new_tokens'] != 64):
        raise ValueError('Use the fixed image-disjoint 64/16 VQA-RAD preparation')
    files = {f'{split}/records.jsonl': (directory / split / 'records.jsonl').read_bytes()
             for split in ('train', 'validation')}
    rows = {split: [json.loads(line) for line in raw.splitlines()] for split, raw in files.items()}
    training, heldout = rows['train/records.jsonl'], rows['validation/records.jsonl']
    for split, records, expected in [('train', training, 64), ('test', heldout, 16)]:
        if len(records) != expected:
            raise ValueError('Unexpected split size')
        for row in records:
            meta = row['metadata']
            if (meta['dataset'] != DATASET or meta['revision'] != DATA_REVISION
                    or meta['source_split'] != split or not row['prompt'] or not row['completion']):
                raise ValueError('Unexpected source row identity')
    train_images = {image_identity(row['image_base64']) for row in training}
    eval_images = [image_identity(row['image_base64']) for row in heldout]
    if len(set(eval_images)) != 16 or train_images.intersection(eval_images):
        raise ValueError('Evaluation images must be unique and disjoint from training')
    if Counter(row['metadata']['answer_type'] for row in heldout) != {'closed': 8, 'open': 8}:
        raise ValueError('Expected eight closed and eight open questions')
    return files, heldout, report


def scores(prediction: str, reference: str) -> dict[str, float]:
    def normalized(value: str) -> str:
        return ' '.join(value.casefold().split())
    predicted = Counter(re.findall(r'\w+', normalized(prediction)))
    expected = Counter(re.findall(r'\w+', normalized(reference)))
    overlap = sum((predicted & expected).values())
    total = sum(predicted.values()) + sum(expected.values())
    exact = float(normalized(prediction) == normalized(reference))
    return {'exact_match': exact, 'token_f1': 2 * overlap / total if total else exact}


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError('No answers to score')
    result: dict[str, Any] = {metric: sum(row[metric] for row in rows) / len(rows)
                              for metric in ('exact_match', 'token_f1')}
    result['samples'] = len(rows)
    for answer_type in ('closed', 'open'):
        selected = [row for row in rows if row['answer_type'] == answer_type]
        if not selected:
            raise ValueError('Missing answer type')
        result[answer_type] = {'samples': len(selected),
            'exact_match': sum(row['exact_match'] for row in selected) / len(selected)}
    return result


def training_metrics(path: Path) -> dict[str, Any]:
    metrics = [json.loads(line) for line in path.read_text().splitlines()]
    losses = [row['data']['loss'] for row in metrics]
    if ([row['step'] for row in metrics] != list(range(1, 33))
            or not all(type(loss) in (int, float) and math.isfinite(loss) for loss in losses)):
        raise RuntimeError('Expected 32 finite optimizer losses')
    return {'steps': len(metrics), 'first_loss': losses[0], 'final_loss': losses[-1]}


class Workflow:
    def __init__(self, args: argparse.Namespace, home: str) -> None:
        self.args = args
        self.output: Path = args.output.resolve()
        self.env = os.environ.copy()
        prefix = f'ENVLOOP_{args.env.upper()}_'
        for name in ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID'):
            value = os.environ.get(prefix + name)
            if not value:
                raise ValueError(f'Missing {prefix}{name}')
            self.env['ENVLOOP_' + name] = value
        self.env['ENVLOOP_HOME'] = home
        executable = shutil.which(args.cli)
        if executable is None:
            raise ValueError('EnvLoop CLI not found')
        self.executable = executable
        self.run_id = uuid4().hex
        self.jobs: dict[str, Any] = {}
        self.report: dict[str, Any] = {'status': 'running', 'env': args.env, 'run_id': self.run_id,
            'base_url': self.env['ENVLOOP_BASE_URL'], 'model': MODEL, 'revision': REVISION,
            'cookbook_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'dataset': DATASET, 'dataset_revision': DATA_REVISION, 'jobs': self.jobs,
            'assets': {}, 'commands': [], 'max_cost_usd': args.max_cost_usd,
            'scope': 'Public inference on the fixed 16-row subset; not an official or clinical benchmark'}
        self.deadline = time.monotonic() + args.timeout_seconds

    def save(self) -> None:
        write_json(self.output / 'report.json', self.report)

    def cli(self, *args: str, timeout: int = 180) -> Any:
        command = [self.executable, *args, '--json']
        entry: dict[str, Any] = {'argv': command, 'returncode': None}
        self.report['commands'].append(entry)
        try:
            result = subprocess.run(command, env=self.env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=timeout, cwd=ROOT)
            entry['returncode'] = result.returncode
            if result.returncode:
                write_json(self.output / f'cli-error-{len(self.report["commands"]):04d}.json',
                           {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
                if args[:2] == ('job', 'get'):
                    try:
                        terminal = json.loads(result.stdout)
                    except ValueError:
                        terminal = None
                    if (isinstance(terminal, dict) and terminal.get('job_id') == args[2]
                            and terminal.get('status') in TERMINAL):
                        return terminal
                match = re.search(r'^Error: ([A-Z][A-Z0-9_]*)', result.stderr, re.MULTILINE)
                code = match.group(1) if match else 'CLI_ERROR'
                raise RuntimeError(f'{" ".join(args[:2])} failed ({code})')
            return json.loads(result.stdout)
        finally:
            self.save()

    def pages(self, *args: str) -> Iterator[dict[str, Any]]:
        cursor: tuple[str, ...] = ()
        while True:
            page = self.cli(*args, *cursor)
            yield from page['items']
            if not page.get('next_cursor'):
                return
            cursor = ('--cursor', page['next_cursor'])

    def asset(self, kind: str, ref: str) -> dict[str, Any]:
        asset = self.cli(kind, 'get', ref)['asset']
        if asset['status'] != 'ready' or not re.fullmatch(r'[0-9a-f]{64}', asset['manifest_sha256']):
            raise RuntimeError(f'{kind} is not ready with a content digest')
        self.report['assets'][kind if kind != 'recipe' else ref] = asset
        return {key: asset[key] for key in ('uri', 'manifest_sha256')}

    def preflight(self) -> None:
        if self.cli('auth', 'status', '--check')['check'] != 'access_confirmed':
            raise RuntimeError('Public API authentication failed')
        refs = tomllib.loads(self.args.config.read_text())['assets']
        if not re.fullmatch(r'envloop://runners/envloop/bash@[0-9a-f]{40}', refs['runner']):
            raise ValueError('Pin the Bash Runner commit in assets.toml')
        runner = self.cli('runner', 'get', refs['runner'])
        if runner['status'] != 'ready' or runner.get('native_ready') is not True:
            raise RuntimeError('The pinned Bash Runner is not ready')
        self.report['assets']['runner'] = refs['runner']
        roles = ('train', 'inference', 'baseline') if self.args.compare_baseline else ('train', 'inference')
        for role in roles:
            if not re.fullmatch(r'envloop://recipes/[^@\s]+@[0-9a-f]{64}', refs[role]):
                raise ValueError('Pin the selected published Recipe digests in assets.toml')
            self.report['assets'][role] = self.asset('recipe', refs[role])
        if self.args.checkpoint:
            self.report['assets']['checkpoint'] = self.verify_checkpoint(self.args.checkpoint)
        self.save()

    def guard(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Workflow deadline reached')
        costs = {}
        for role, entry in self.jobs.items():
            if not entry.get('released') and time.time() >= entry['deadline_unix']:
                raise TimeoutError(f'{role} deadline reached')
            if not entry.get('job_id'):
                continue
            job = self.cli('job', 'get', entry['job_id'])
            detail = job.get('inference') or job.get('training') or {}
            cost = detail.get('estimated_cost') or job.get('cost') or {}
            total = float(cost.get('total_usd') or 0)
            if not math.isfinite(total) or total < 0:
                raise RuntimeError('Invalid public cost')
            costs[role] = total
        self.report['observed_platform_cost_usd'] = costs
        self.save()
        if sum(costs.values()) >= self.args.max_cost_usd * 0.9:
            raise RuntimeError('Observed platform spend reached the stop threshold')

    def submit(self, role: str, kind: str, *, reference: bool = False, **fields: Any) -> str:
        self.guard()
        assets = self.report['assets']
        request_id = f'glm53-vqarad-{role}-{self.run_id}'
        resources = job_resources(self.args, inference=kind == 'inference' and not reference)
        if kind == 'inference' and not reference and self.args.inference_image:
            fields.setdefault('params', {})['image'] = self.args.inference_image
        spec = {'schema': 'envloop.job/v2', 'type': kind, 'name': f'glm53-vqarad-{role}-{self.run_id[:8]}',
            'runner': assets['runner'].removeprefix('envloop://runners/'),
            'recipe': assets['baseline' if reference else kind]['uri'].removeprefix('envloop://recipes/'),
            'resources': resources, **fields}
        path = self.output / f'{role}-request.json'
        write_json(path, {'request_id': request_id, 'spec': spec})
        resolve_path = self.output / f'{role}-resolve-request.json'
        write_json(resolve_path, {'spec': spec})
        resolved = self.cli('job', 'resolve', '--spec', str(resolve_path))
        write_json(self.output / f'{role}-resolved.json', resolved)
        frozen = resolved['spec']
        if '@sha256:' not in frozen['params']['image'] or frozen['resources'] != resources:
            raise RuntimeError('Expected the pinned image and requested GPU/disk resources')
        if kind == 'inference':
            params = frozen['params']
            if params['model'] != MODEL or params['revision'] != REVISION:
                raise RuntimeError('Unexpected frozen inference configuration')
            if reference:
                if params['max_model_len'] != 4096 or params['seed'] != 42:
                    raise RuntimeError('Unexpected frozen training-runtime reference configuration')
            elif (params['tensor_parallel_size'] != resources['gpus'] or params['extensions'] != ['glm_lora', 'nf4']
                    or params['engine_args']['quantization'] != 'envloop_nf4'):
                raise RuntimeError('Expected the vLLM NF4 inference configuration')
            signature = {key: params[key] for key in params if key != 'timeout_seconds'}
            key = 'baseline_config' if reference else 'inference_config'
            if self.report.setdefault(key, signature) != signature:
                raise RuntimeError('Base and LoRA inference settings differ')
        self.jobs[role] = {'type': kind, 'request_id': request_id,
                           'deadline_unix': time.time() + self.args.job_timeout_seconds}
        self.save()
        receipt = self.cli('job', 'submit', '--type', kind, '--spec', str(path))
        self.jobs[role]['job_id'] = receipt['job_id']
        self.save()
        print('SUBMITTED', role, receipt['job_id'], flush=True)
        return receipt['job_id']

    def wait(self, role: str) -> dict[str, Any]:
        previous = None
        while True:
            self.guard()
            job = self.cli('job', 'get', self.jobs[role]['job_id'])
            detail = job.get('inference') or job.get('training') or {}
            state = (job['status'], detail.get('service_status') or detail.get('state'))
            if state != previous:
                print('STATE', role, state, flush=True)
                previous = state
            if self.jobs[role]['type'] == 'inference' and state[1] == 'READY' and state[0] not in TERMINAL:
                return job
            if state[0] in TERMINAL:
                if self.jobs[role]['type'] == 'train' and state[0] in {'completed', 'succeeded'}:
                    return job
                write_json(self.output / f'{role}-terminal.json', job)
                raise RuntimeError(f'{role} terminated before acceptance: {state}')
            time.sleep(10)

    def release(self, role: str) -> None:
        entry = self.jobs[role]
        if entry.get('released'):
            return
        if not entry.get('job_id'):
            matches = [job['job_id'] for job in self.pages('job', 'list', '--type', entry['type'])
                       if job.get('request_id') == entry['request_id']]
            if len(matches) > 1:
                raise RuntimeError('Ambiguous submission identity')
            if not matches:
                raise RuntimeError('Unable to confirm submission outcome; retain the request receipt')
            entry['job_id'] = matches[0]
        job_id = entry['job_id']
        job = self.cli('job', 'get', job_id)
        if job['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            job = self.cli('job', 'get', job_id)
            detail = job.get('inference') or job.get('training') or {}
            cleaned = detail.get('cleanup_confirmed') is True
            if entry['type'] == 'inference':
                replicas = detail.get('replicas') or {}
                cleaned = (cleaned and detail.get('service_status') == 'DELETED'
                           and replicas.get('active') == replicas.get('ready') == 0)
            if job['status'] in TERMINAL and cleaned:
                entry['released'] = True
                write_json(self.output / f'{role}-release.json', job)
                self.save()
                print('RELEASED', role, flush=True)
                return
            time.sleep(5)
        raise TimeoutError(f'{role} resource release not confirmed')

    def prepare(self, files: dict[str, bytes]) -> dict[str, Any]:
        if self.args.dataset:
            asset = self.asset('dataset', self.args.dataset)
        else:
            data_dir = self.output / 'dataset'
            for name, raw in files.items():
                path = data_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            manifest = self.output / 'dataset.json'
            write_json(manifest, {'schema': 'envloop.dataset-records/v3',
                'dataset': {'namespace': 'example', 'name': 'glm53-vqa-rad', 'version': self.run_id, 'type': 'record'},
                'config': 'default', 'splits': {split: f'{split}/records.jsonl' for split in ('train', 'validation')},
                'format': 'jsonl', 'source': {'repository': 'https://huggingface.co/datasets/' + DATASET,
                    'commit': DATA_REVISION},
                'files': [{'path': name, 'size': len(raw), 'sha256': digest(raw)} for name, raw in files.items()]})
            receipt = self.cli('dataset', 'create', '--file', str(manifest), '--directory', str(data_dir),
                '--wait', '--timeout', '300', timeout=330)
            asset = self.asset('dataset', receipt['asset']['uri'])
        for split in ('train', 'validation'):
            target = self.output / f'download-{split}'
            receipt = self.cli('dataset', 'download', asset['uri'], '--config', 'default', '--split', split,
                               '--output', str(target), timeout=330)
            paths = list(target.rglob('records.jsonl'))
            if receipt.get('verified') is not True or len(paths) != 1 or paths[0].read_bytes() != files[f'{split}/records.jsonl']:
                raise RuntimeError('Dataset download differs from fixed preparation')
        self.report['assets']['dataset'] = asset
        self.save()
        return asset

    def verify_checkpoint(self, ref: str, job_id: str | None = None) -> dict[str, Any]:
        row = self.cli('checkpoint', 'get', ref)['asset']
        details = row['details']
        producer = details['manifest']['producer']
        if (row['status'] != 'ready' or details.get('durable') is not True
                or details.get('weights_available') is not True or details.get('upload_actor') != 'worker'
                or not producer['job_id'] or not producer['trial_id']
                or (job_id is not None and producer['job_id'] != job_id)):
            raise RuntimeError('Expected a durable worker-published Checkpoint')
        target = self.output / 'checkpoint'
        receipt = self.cli('checkpoint', 'download', ref, '--output', str(target), timeout=330)
        configs = list(target.rglob('adapter_config.json'))
        if receipt.get('verified') is not True or len(configs) != 1:
            raise RuntimeError('Checkpoint download verification failed')
        config = json.loads(configs[0].read_text())
        if (config['base_model_name_or_path'] != MODEL or config['revision'] != REVISION
                or config['peft_type'] != 'LORA' or config['task_type'] != 'CAUSAL_LM' or config['r'] != 8):
            raise RuntimeError('Checkpoint is not the fixed GLM rank-8 causal-LM adapter')
        self.report['checkpoint_producer'] = producer
        return {key: row[key] for key in ('uri', 'manifest_sha256')}

    def train(self, dataset: dict[str, Any]) -> dict[str, Any]:
        job_id = self.submit('train', 'train', inputs={'train_dataset': dataset | {'config': 'default', 'split': 'train'}},
            params={'max_steps': 32, 'max_length': 4096, 'seed': 42, 'learning_rate': 0.0001,
                'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 4,
                'timeout_seconds': self.args.job_timeout_seconds, 'max_retries': 0},
            repeat=1, budget={'max_cost_usd': 41},
            outputs={'model': 'example/glm53-vqa-rad', 'revision': self.run_id})
        self.wait('train')
        self.release('train')
        checkpoints = list(self.pages('checkpoint', 'list', '--job-id', job_id))
        if len(checkpoints) != 1:
            raise RuntimeError('Expected exactly one worker-published Checkpoint')
        checkpoint = self.verify_checkpoint(checkpoints[0]['uri'], job_id)
        trials = list(self.pages('trial', 'list', '--job-id', job_id))
        if len(trials) != 1 or trials[0]['trial_id'] != self.report['checkpoint_producer']['trial_id']:
            raise RuntimeError('Checkpoint Trial identity mismatch')
        self.cli('trial', 'artifact', 'download', trials[0]['trial_id'],
                 '--output', str(self.output / 'train-artifacts'), timeout=330)
        paths = list((self.output / 'train-artifacts').rglob('native-metrics.jsonl'))
        if len(paths) != 1:
            raise RuntimeError('Missing native training metrics')
        self.report['training'] = {'job_id': job_id, **training_metrics(paths[0])}
        self.report['assets']['checkpoint'] = checkpoint
        self.save()
        return checkpoint

    def evaluate(self, role: str, rows: list[dict[str, Any]], checkpoint: dict[str, Any] | None = None,
                 *, reference: bool = False) -> list[dict[str, Any]]:
        params = {'max_retries': 0} if reference else {'tensor_parallel_size': self.args.inference_gpus, 'max_retries': 0}
        job_id = self.submit(role, 'inference', reference=reference,
            inputs={'checkpoint': checkpoint} if checkpoint else {}, params=params,
            scaling={'min_replicas': 1, 'max_replicas': 1})
        predictions = []
        try:
            alias = self.wait(role)['inference']['model']
            self.jobs[role]['model_alias'] = alias
            request_path = self.output / f'{role}-chat.json'
            with (self.output / f'{role}-answers.jsonl').open('x') as stream:
                for index, row in enumerate(rows):
                    self.guard()
                    raw = request_image(row['image_base64'])
                    write_json(request_path, {'model': alias, 'messages': [{'role': 'user', 'content': [
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(raw).decode()}},
                        {'type': 'text', 'text': row['prompt']}]}], 'temperature': 0, 'max_tokens': 64,
                        'chat_template_kwargs': {'enable_thinking': False}})
                    request_timeout = 300 if index == 0 else 120
                    response = self.cli('job', 'chat', job_id, '--spec', str(request_path),
                                        '--timeout-seconds', str(request_timeout), timeout=request_timeout + 30)
                    write_json(self.output / f'{role}-response-{index:02d}.json', response)
                    choice = response['choices'][0]
                    answer = choice['message'].get('content')
                    served_model = response.get('model')
                    if not isinstance(served_model, str) or not served_model:
                        raise RuntimeError('Inference did not identify its served model')
                    if self.jobs[role].setdefault('served_model', served_model) != served_model:
                        raise RuntimeError('Inference changed its served model')
                    if not isinstance(answer, str) or not answer.strip() or choice['finish_reason'] != 'stop':
                        raise RuntimeError('Incomplete or empty model answer')
                    observed = {'index': index, 'source_index': row['metadata']['source_index'],
                        'request_image_sha256': digest(raw),
                        'answer_type': row['metadata']['answer_type'], 'reference': row['completion'],
                        'prediction': answer, 'served_model': served_model, 'finish_reason': choice['finish_reason'],
                        **scores(answer, row['completion'])}
                    predictions.append(observed)
                    stream.write(json.dumps(observed, ensure_ascii=False) + '\n')
                    stream.flush()
                    print('ANSWER', role, index + 1, observed['exact_match'], flush=True)
        finally:
            self.release(role)
        return predictions

    def run(self, files: dict[str, bytes], rows: list[dict[str, Any]], preparation: dict[str, Any]) -> None:
        self.report['data_sha256'] = {name: digest(raw) for name, raw in files.items()}
        self.report['preparation'] = preparation
        self.preflight()
        dataset = self.prepare(files)
        checkpoint = self.report['assets'].get('checkpoint') or self.train(dataset)
        reference_base: list[dict[str, Any]] = []
        reference_lora: list[dict[str, Any]] = []
        if self.args.compare_baseline:
            reference_base = self.evaluate('reference-base', rows, reference=True)
            reference_lora = self.evaluate('reference-lora', rows, checkpoint, reference=True)
        base = self.evaluate('base', rows)
        lora = self.evaluate('lora', rows, checkpoint)
        for before, after in zip(base, lora, strict=True):
            if any(before[key] != after[key] for key in ('index', 'source_index', 'reference', 'request_image_sha256')):
                raise RuntimeError('Unpaired evaluation answers')
        before, after = summary(base), summary(lora)
        gain = after['exact_match'] - before['exact_match']
        self.report['scores'] = {'base': before, 'lora': after, 'exact_match_delta': gain,
            'token_f1_delta': after['token_f1'] - before['token_f1'], 'passed': gain > 0}
        write_json(self.output / 'paired-scores.json', [
            {'index': old['index'], 'source_index': old['source_index'], 'reference': old['reference'],
             'base_prediction': old['prediction'], 'lora_prediction': new['prediction'],
             'exact_match_delta': new['exact_match'] - old['exact_match'],
             'token_f1_delta': new['token_f1'] - old['token_f1']}
            for old, new in zip(base, lora, strict=True)])
        self.save()
        if self.args.compare_baseline:
            alignment: dict[str, Any] = {'scope': 'Normalized greedy answers on the fixed holdout; not logit equivalence'}
            paired = []
            for name, served, expected in [('base', base, reference_base), ('lora', lora, reference_lora)]:
                matches = 0
                for actual, reference_row in zip(served, expected, strict=True):
                    if any(actual[key] != reference_row[key]
                           for key in ('index', 'source_index', 'reference', 'request_image_sha256')):
                        raise RuntimeError('Unpaired NF4 reference answers')
                    agreed = ' '.join(actual['prediction'].casefold().split()) == ' '.join(reference_row['prediction'].casefold().split())
                    matches += int(agreed)
                    paired.append({'role': name, 'index': actual['index'], 'source_index': actual['source_index'],
                        'request_image_sha256': actual['request_image_sha256'], 'reference': actual['reference'],
                        'vllm_prediction': actual['prediction'], 'baseline_prediction': reference_row['prediction'],
                        'agreed': agreed})
                alignment[name] = {'agreed': matches, 'total': len(expected), 'baseline_scores': summary(expected)}
            alignment['passed'] = all(row['agreed'] for row in paired)
            self.report['nf4_reference'] = alignment
            write_json(self.output / 'nf4-reference-pairs.json', paired)
            self.save()
            if not alignment['passed']:
                raise RuntimeError('vLLM NF4 answers differ from the training-runtime reference')
        if gain <= 0:
            raise RuntimeError(f'Independent exact-match gain did not improve: {gain:+.4f}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=('local', 'staging'), default='local')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('assets.toml'))
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--dataset')
    parser.add_argument('--checkpoint', help='Reuse a published GLM adapter instead of training again')
    parser.add_argument('--compare-baseline', action='store_true',
                        help='Also compare both vLLM Jobs with the temporary Unsloth NF4 reference Recipe')
    parser.add_argument('--inference-gpus', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--inference-image', help='Override the vLLM image with an immutable @sha256 digest')
    parser.add_argument('--memory-gib', type=int, default=512, help='Host RAM requested by every JobSpec')
    parser.add_argument('--shm-gib', type=int, default=32, help='Shared memory requested by every JobSpec')
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/glm53-vqa-rad')
    parser.add_argument('--max-cost-usd', type=float, default=80, help='Observed platform billing threshold; not Provider invoice spend')
    parser.add_argument('--timeout-seconds', type=int, default=14400)
    parser.add_argument('--job-timeout-seconds', type=int, default=5400,
                        help='Per-Job deadline including provisioning, downloads and inference')
    parser.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0 or args.timeout_seconds < 60:
        parser.error('Use positive cost and a timeout of at least 60 seconds')
    if args.memory_gib < 64 or not 1 <= args.shm_gib <= args.memory_gib:
        parser.error('Use at least 64 GiB host RAM and shared memory within the host RAM request')
    if args.job_timeout_seconds < 60:
        parser.error('Use a per-Job timeout of at least 60 seconds')
    if args.inference_image and not re.fullmatch(r'[^\s@]+@sha256:[0-9a-f]{64}', args.inference_image):
        parser.error('--inference-image requires an immutable @sha256 digest')
    if not (args.plan or args.check or args.confirm_paid):
        parser.error('GPU execution requires --confirm-paid')
    if not args.check and args.data_dir is None:
        parser.error('--data-dir is required for plan or execution')
    files: dict[str, bytes] = {}
    rows: list[dict[str, Any]] = []
    preparation: dict[str, Any] = {}
    if not args.check:
        files, rows, preparation = load_data(args.data_dir)
    if args.plan:
        print(json.dumps({'preparation': preparation, 'files_sha256': {name: digest(raw) for name, raw in files.items()},
            'train_resources': job_resources(args), 'inference_resources': job_resources(args, inference=True),
            'baseline_resources': job_resources(args) if args.compare_baseline else None,
            'inference_image': args.inference_image, 'job_timeout_seconds': args.job_timeout_seconds,
            'training_reused': bool(args.checkpoint)}, indent=2))
        return 0
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, interrupt)
    with tempfile.TemporaryDirectory(prefix='glm53-vqarad-cli-') as home:
        workflow = Workflow(args, home)
        workflow.save()
        try:
            if args.check:
                workflow.preflight()
            else:
                workflow.run(files, rows, preparation)
            workflow.report['status'] = 'passed'
        except (Exception, KeyboardInterrupt) as error:
            workflow.report.update(status='failed', error_type=type(error).__name__)
            if isinstance(error, (RuntimeError, ValueError, TimeoutError)):
                workflow.report['error'] = str(error)
            print('FAILED', type(error).__name__, workflow.report.get('error', ''), flush=True)
        finally:
            failures = {}
            for role in reversed(workflow.jobs):
                try:
                    workflow.release(role)
                except Exception as error:
                    failures[role] = type(error).__name__
            if failures:
                workflow.report.update(status='failed', cleanup_errors=failures)
            workflow.save()
    return 0 if workflow.report['status'] == 'passed' else 1


def interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


if __name__ == '__main__':
    raise SystemExit(main())
