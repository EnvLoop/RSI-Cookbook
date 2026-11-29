"""Run the complete PCB-Bench Task 2 VLM SFT workflow."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]

PCB_SOURCE = 'https://github.com/digailab/PCB-Bench'
PCB_REVISION = '7a4e48505c3f80b107dd798ee9ff71898886f4a9'
PCB_TASK = 'Task2-Image-Text-QA_and_CQ_evaluation'
MODELS = {
    'qwen38-27b': ('Qwen/Qwen3.8-27B', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0', 'pcb-task2-qwen38'),
    'qwen35-4b': ('Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', 'pcb-task2-qwen35-4b'),
}
SPLITS = {
    'train': {'bm2.routed.png', 'interf_u.png', 'kit-dev-coldfire-xilinx_5213.png',
              'output.bm2.artificial_drv.png', 'output.test_16net_2layer_drv.png', 'sonde xilinx.png'},
    'dev': {'ecc83-pp_v2_drv.png', 'para_5.1.2.routed.png'},
    'eval': {'carte_test.png', 'output.variant_006_drv.png'},
}
EXPECTED_COUNTS = {('train', 'placement'): 35, ('train', 'routing'): 25,
                   ('dev', 'placement'): 10, ('dev', 'routing'): 10,
                   ('eval', 'placement'): 10, ('eval', 'routing'): 10}
RESOURCES = {'gpu_type': 'H100', 'gpus': 1, 'cpus': 8, 'memory_mb': 65536,
             'storage_mb': 153600, 'shm_mb': 16384}
TERMINAL = {'succeeded', 'completed', 'failed', 'cancelled'}
TRANSIENT_READ_ERRORS = {'SOURCE_UNAVAILABLE', 'NETWORK_ERROR', 'REQUEST_TIMEOUT', 'RESPONSE_INTERRUPTED'}
PUNCTUATION = re.compile(r'''[，。！？、；："'()（）【】\[\]{}《》<>,.!?;:\-\s]+''')


@dataclass(frozen=True)
class Question:
    key: str
    group: str
    split: str
    board: str
    image: str
    prompt: str
    answer: str


def git(directory: Path, *args: str) -> bytes:
    return subprocess.check_output(['git', '-C', str(directory), *args])


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_questions(checkout: Path) -> list[Question]:
    from PIL import Image

    split_by_board = {board: split for split, boards in SPLITS.items() for board in boards}
    image_cache: dict[str, str] = {}
    image_splits: dict[str, str] = {}
    questions: list[Question] = []
    for group in ('placement', 'routing'):
        file = f'{PCB_TASK}/data/qa/{group}_qa_final.jsonl'
        for line in git(checkout, 'show', f'{PCB_REVISION}:{file}').splitlines():
            row = json.loads(line)
            board = Path(row['ImagePath']).name
            split = split_by_board[board]
            if row['ImagePath'] != f'data/image_qa_png/{board}':
                raise ValueError('Unexpected PCB-Bench asset path')
            if board not in image_cache:
                raw = git(checkout, 'show', f'{PCB_REVISION}:{PCB_TASK}/{row["ImagePath"]}')
                with Image.open(io.BytesIO(raw), formats=['PNG']) as original, io.BytesIO() as output:
                    image = original.convert('RGB')
                    image.thumbnail((576, 576))
                    image.save(output, format='JPEG', quality=70)
                    compressed = output.getvalue()
                for checksum in (digest(raw), digest(compressed)):
                    if image_splits.setdefault(checksum, split) != split:
                        raise ValueError('A board image crosses dataset splits')
                image_cache[board] = base64.b64encode(compressed).decode('ascii')
            if not all(isinstance(row[key], str) and row[key].strip() for key in ('Question', 'Answer')):
                raise ValueError('PCB-Bench QA requires a question and a reference')
            questions.append(Question(f'{group}:{row["Id"]}', group, split, board, image_cache[board],
                                      f'Question: {row["Question"]}', row['Answer']))
    if (Counter((case.split, case.group) for case in questions) != EXPECTED_COUNTS
            or len({case.key for case in questions}) != len(questions)
            or set(image_cache) != set(split_by_board)):
        raise ValueError('PCB-Bench question or board inventory does not match the fixed split')
    return questions


def char_f1(prediction: str, reference: str) -> float:
    if not prediction or not reference:
        return 0.0
    predicted = set(PUNCTUATION.sub('', prediction))
    expected = set(PUNCTUATION.sub('', reference))
    size = len(predicted) + len(expected)
    return 2 * len(predicted & expected) / size if size else 1.0


def messages(case: Question) -> list[dict[str, Any]]:
    return [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + case.image}},
        {'type': 'text', 'text': case.prompt},
    ]}]


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_training_data(target: Path, questions: list[Question], version: str) -> tuple[Path, Path, str]:
    rows = [dict(image_base64=case.image, prompt=case.prompt, completion=case.answer)
            for case in questions if case.split == 'train']
    files = target / 'files'
    (files / 'train').mkdir(parents=True)
    relative = 'train/records.jsonl'
    raw = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
    (files / relative).write_bytes(raw)
    checksum = digest(raw)
    manifest = target / 'manifest.json'
    write_json(manifest, {
        'schema': 'envloop.dataset-records/v3',
        'dataset': {'namespace': 'smoke', 'name': 'pcb-task2-vlm', 'version': version, 'type': 'record'},
        'config': 'default', 'splits': {'train': relative}, 'format': 'jsonl',
        'source': {'repository': PCB_SOURCE, 'commit': PCB_REVISION},
        'files': [{'path': relative, 'size': len(raw), 'sha256': checksum}],
    })
    return manifest, files, checksum


def score_run(records: list[dict[str, Any]]) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for split in ('dev', 'eval'):
        selected = [entry for entry in records if entry['split'] == split]
        scores[split] = {'overall': mean(entry['char_f1'] for entry in selected),
                         **{group: mean(entry['char_f1'] for entry in selected if entry['group'] == group)
                            for group in ('placement', 'routing')}}
    return scores


class CliError(RuntimeError):
    def __init__(self, command: tuple[str, ...], stderr: str) -> None:
        match = re.search(r'^Error: ([A-Z][A-Z0-9_]*)', stderr, re.MULTILINE)
        self.code = match.group(1) if match else 'CLI_ERROR'
        super().__init__(f'{" ".join(command[:2])} failed ({self.code})')


class Smoke:
    def __init__(self, args: argparse.Namespace, home: Path) -> None:
        prefix = f'ENVLOOP_{args.env.upper()}_'
        base_url: str | None = args.base_url or os.environ.get(prefix + 'BASE_URL') or os.environ.get('ENVLOOP_BASE_URL')
        api_key = os.environ.get(prefix + 'API_KEY') or os.environ.get('ENVLOOP_API_KEY')
        workspace_id = os.environ.get(prefix + 'WORKSPACE_ID') or os.environ.get('ENVLOOP_WORKSPACE_ID')
        project_id = os.environ.get(prefix + 'PROJECT_ID') or os.environ.get('ENVLOOP_PROJECT_ID')
        connection: dict[str, str] = {}
        for name, value in (('BASE_URL', base_url), ('API_KEY', api_key),
                            ('WORKSPACE_ID', workspace_id), ('PROJECT_ID', project_id)):
            if not value:
                raise ValueError(f'Missing EnvLoop setting for {args.env}: {name}')
            connection['ENVLOOP_' + name] = value
        self.args = args
        self.model, self.model_revision, self.checkpoint_name = MODELS[args.model]
        self.output: Path = args.output.resolve()
        self.env = os.environ.copy()
        self.env.update(connection, ENVLOOP_HOME=str(home))
        executable = shutil.which(str(args.cli))
        if executable is None:
            raise ValueError(f'EnvLoop CLI was not found: {args.cli}')
        self.executable = str(Path(executable).resolve())
        self.owner = {'workspace_id': workspace_id, 'project_id': project_id}
        self.run_id = uuid4().hex
        self.jobs: dict[str, dict[str, Any]] = {}
        self.report: dict[str, Any] = {'status': 'running', 'env': args.env, 'scope': self.owner,
            'base_url': base_url, 'run_id': self.run_id, 'model': self.model, 'pcb_source': PCB_SOURCE,
            'model_revision': self.model_revision, 'pcb_revision': PCB_REVISION,
            'trainer': args.trainer, 'max_steps': args.max_steps,
            'driver_revision': git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
            'jobs': self.jobs, 'commands': [], 'assets': {}, 'max_cost_usd': args.max_cost_usd}
        self.last_cost_check = 0.0

    def save(self) -> None:
        write_json(self.output / 'report.json', self.report)

    def cli(self, *args: str, timeout: int = 180) -> Any:
        command = [self.executable, *args, '--json']
        entry: dict[str, Any] = {'argv': command, 'returncode': None}
        self.report['commands'].append(entry)
        try:
            result = subprocess.run(command, cwd=ROOT, env=self.env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=timeout)
            entry['returncode'] = result.returncode
            if result.returncode:
                if args[:2] == ('job', 'get') and result.stdout.strip():
                    try:
                        job = json.loads(result.stdout)
                    except json.JSONDecodeError:
                        job = None
                    if isinstance(job, dict) and job.get('job_id') == args[2] and job.get('status') in TERMINAL:
                        return job
                raise CliError(args, result.stderr)
            return json.loads(result.stdout)
        finally:
            self.save()

    def owned_asset(self, asset: dict[str, Any]) -> dict[str, Any]:
        if asset['status'] != 'ready' or asset['owner'] != self.owner:
            raise RuntimeError('Expected a ready asset in the smoke project')
        return {key: asset[key] for key in ('uri', 'manifest_sha256')}

    def preflight(self) -> None:
        result = self.read(lambda: self.cli('auth', 'status', '--check'))
        if result['check'] != 'access_confirmed':
            raise RuntimeError('Public API authentication failed')

        with self.args.config.open('rb') as stream:
            refs = tomllib.load(stream)['assets']
        runner = refs.get('runner')
        if not isinstance(runner, str) or not re.fullmatch(r'envloop://runners/envloop/bash@[0-9a-f]{40}', runner):
            raise ValueError('assets.runner must pin the envloop/bash Runner commit')
        row = self.read(lambda: self.cli('runner', 'get', runner), runner)
        if (row['status'] != 'ready' or row.get('native_ready') is not True
                or f"envloop://runners/{row['name']}@{row['revision']}" != runner):
            raise RuntimeError(f'The pinned Bash Runner is not ready: {runner}')
        if self.args.env == 'prod' and row.get('visibility') != 'public':
            raise RuntimeError(f'The pinned Bash Runner is not public: {runner}')
        assets = self.report['assets']
        assets['runner'] = runner.removeprefix('envloop://runners/')
        for role in (('train',) if self.args.train_only else ('train', 'inference')):
            uri = refs.get(role)
            if not isinstance(uri, str) or not re.fullmatch(r'envloop://recipes/[^@\s]+@[0-9a-f]{64}', uri):
                raise ValueError(f'assets.{role} must pin a published Recipe digest')
            asset = self.read(lambda: self.cli('recipe', 'get', uri), uri)['asset']
            if (asset['status'] != 'ready' or asset['uri'] != uri
                    or asset['manifest_sha256'] != uri.rsplit('@', 1)[1]):
                raise RuntimeError(f'The pinned {role} Recipe is not ready: {uri}')
            if self.args.env == 'prod' and asset.get('visibility') != 'public' and asset.get('owner') != self.owner:
                raise RuntimeError(f'The pinned {role} Recipe is neither public nor owned by this project: {uri}')
            assets[role] = {key: asset[key] for key in ('uri', 'manifest_sha256')}
        if self.args.trainer and not assets['train']['uri'].startswith('envloop://recipes/envloop/train-sft@'):
            raise ValueError('--trainer requires a pinned envloop/train-sft Recipe')
        if 'dataset' in refs or 'dataset_sha256' in refs or self.args.env == 'prod':
            uri = refs.get('dataset')
            checksum = refs.get('dataset_sha256')
            if not isinstance(uri, str) or not re.fullmatch(r'envloop://datasets/[^@\s]+@[^@/\s]+', uri):
                raise ValueError('assets.dataset must pin a public PCB-Bench Dataset version')
            if not isinstance(checksum, str) or not re.fullmatch(r'[0-9a-f]{64}', checksum):
                raise ValueError('assets.dataset_sha256 must pin the SHA-256 of train/records.jsonl')
            asset = self.read(lambda: self.cli('dataset', 'get', uri), uri)['asset']
            if asset['status'] != 'ready' or asset['uri'] != uri or asset.get('visibility') != 'public':
                raise RuntimeError(f'The pinned PCB-Bench Dataset is not ready and public: {uri}')
            manifest = asset['details']['manifest']
            if (manifest['source'] != {'repository': PCB_SOURCE, 'commit': PCB_REVISION}
                    or manifest['config'] != 'default' or manifest['splits'].get('train') != 'train/records.jsonl'):
                raise RuntimeError('The pinned Dataset must contain the fixed PCB-Bench train split')
            self.verify_training_data({key: asset[key] for key in ('uri', 'manifest_sha256')}, checksum)
        self.save()

    def read(self, method: Callable[[], dict[str, Any]], identifier: str = 'preflight') -> dict[str, Any]:
        for delay in (2, 5, 10, 15, 15, 0):
            try:
                return method()
            except (CliError, subprocess.TimeoutExpired) as error:
                code = error.code if isinstance(error, CliError) else 'REQUEST_TIMEOUT'
                if not delay or code not in TRANSIENT_READ_ERRORS:
                    raise
                self.report.setdefault('read_retries', []).append({'id': identifier, 'code': code})
                self.save()
                time.sleep(delay)
        raise AssertionError('Read retry schedule ended without a result')

    def job(self, job_id: str) -> dict[str, Any]:
        return self.read(lambda: self.cli('job', 'get', job_id), job_id)

    def spend(self, force: bool = False) -> None:
        if not force and time.monotonic() - self.last_cost_check < 45:
            return
        self.last_cost_check = time.monotonic()
        costs: dict[str, float] = {}
        for role, record in self.jobs.items():
            if 'job_id' not in record:
                continue
            job = self.job(record['job_id'])
            detail = job.get('inference') or job.get('training') or {}
            billing = detail.get('estimated_cost') or job.get('cost') or {}
            total = float(billing.get('total_usd') or 0)
            if not math.isfinite(total) or total < 0:
                raise ValueError('Invalid public Job cost')
            costs[role] = total
        self.report['observed_costs_usd'] = costs
        self.save()
        if self.args.max_cost_usd is not None and sum(costs.values()) >= self.args.max_cost_usd * 0.9:
            raise RuntimeError('Observed spend reached the stop threshold')

    def submit(self, role: str, kind: str, **fields: Any) -> str:
        self.spend(force=True)
        if self.args.image:
            fields.setdefault('params', {})['image'] = self.args.image
        assets = self.report['assets']
        spec = {'schema': 'envloop.job/v2', 'type': kind, 'name': 'pcb-vlm-' + role,
                'runner': assets['runner'], 'recipe': assets[kind]['uri'].removeprefix('envloop://recipes/'),
                'resources': RESOURCES, **fields}
        request_id = f'pcb-vlm-{role}-{self.run_id}'
        resolve_path = self.output / (role + '-resolve-request.json')
        write_json(resolve_path, {'spec': spec})
        resolved = self.read(lambda: self.cli('job', 'resolve', '--spec', str(resolve_path)), role)
        frozen = resolved['spec']
        image = frozen['params']['image']
        if '@sha256:' not in image or frozen['resources']['gpus'] != 1:
            raise RuntimeError('Expected a digest-pinned one-GPU Job')
        if self.report.setdefault('gpu_image', image) != image:
            raise RuntimeError('The training and inference images differ')
        if kind == 'train' and self.args.trainer and frozen['params'].get('trainer') != self.args.trainer:
            raise RuntimeError('The resolved Job selected a different trainer')
        revision_key = 'revision' if kind == 'inference' else 'model_revision'
        if (frozen['params']['model'], frozen['params'][revision_key]) != (self.model, self.model_revision):
            raise RuntimeError(f'The resolved {kind} Recipe does not match the selected model revision')
        if kind == 'inference' and frozen['params']['engine_args']['image_per_prompt'] != 1:
            raise RuntimeError('Expected the VLM image request mode')
        path = self.output / (role + '-request.json')
        write_json(path, {'request_id': request_id, 'spec': spec})
        write_json(self.output / (role + '-resolved.json'), resolved)
        self.jobs[role] = {'type': kind, 'request_id': request_id}
        self.save()
        try:
            result = self.cli('job', 'submit', '--type', kind, '--spec', str(path))
        except CliError as error:
            self.jobs[role]['submit_error'] = error.code
            raise
        job_id: str = result['job_id']
        self.jobs[role]['job_id'] = job_id
        self.save()
        print('SUBMITTED', role, job_id, flush=True)
        return job_id

    def wait(self, role: str, timeout: int) -> dict[str, Any]:
        entry = self.jobs[role]
        deadline = time.monotonic() + timeout
        last_state = None
        while time.monotonic() < deadline:
            self.spend()
            job = self.job(entry['job_id'])
            detail = job.get('inference') or job.get('training') or {}
            state = (job['status'], detail.get('service_status') or detail.get('state'),
                     detail.get('error_code') or job.get('error'))
            if state != last_state:
                print('STATE', role, *state, flush=True)
                entry.setdefault('states', []).append(state)
                self.save()
                last_state = state
            if entry['type'] == 'inference' and state[1] == 'READY' and job['status'] not in TERMINAL:
                return job
            if job['status'] in TERMINAL:
                if entry['type'] == 'train' and job['status'] in {'completed', 'succeeded'}:
                    return job
                raise RuntimeError(f'{role} terminated with {state}')
            time.sleep(5)
        raise TimeoutError(f'{role} timed out')

    def release(self, role: str) -> None:
        entry = self.jobs[role]
        if entry.get('released'):
            return
        if not entry.get('job_id'):
            matches = [job['job_id'] for job in self.pages('job', 'list', '--type', entry['type'])
                       if job.get('request_id') == entry['request_id']]
            if len(matches) != 1:
                raise RuntimeError(f'Unable to confirm submission outcome for {role}')
            entry['job_id'] = matches[0]
        job_id = entry['job_id']
        before = self.job(job_id)
        if before['status'] not in TERMINAL:
            self.cli('job', 'stop', job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            job = self.job(job_id)
            operation_id = None
            if entry['type'] == 'train':
                released = (job.get('training') or {}).get('cleanup_confirmed') is True
            else:
                detail = job.get('inference') or {}
                replicas = detail.get('replicas') or {}
                operation_id = detail.get('cleanup_operation_id')
                released = (detail.get('cleanup_confirmed') is True and detail.get('service_status') == 'DELETED'
                            and replicas.get('active') == replicas.get('ready') == 0)
            if job['status'] in TERMINAL and released:
                entry['released'] = True
                entry['cleanup_operation_id'] = operation_id
                write_json(self.output / (role + '-release.json'), job)
                self.save()
                print('RELEASED', role, flush=True)
                return
            time.sleep(5)
        raise TimeoutError(f'Release not confirmed for {role}')

    def pages(self, *args: str) -> Iterator[dict[str, Any]]:
        cursor_args: tuple[str, ...] = ()
        while True:
            result = self.read(lambda: self.cli(*args, *cursor_args), ' '.join(args))
            yield from result['items']
            cursor = result.get('next_cursor')
            if not cursor:
                return
            cursor_args = ('--cursor', cursor)

    def evaluate(self, role: str, cases: list[Question], checkpoint: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        job_id = self.submit(role, 'inference', inputs={'checkpoint': checkpoint} if checkpoint else {},
                             scaling={'min_replicas': 1, 'max_replicas': 1})
        return self.collect_answers(role, cases, job_id)

    def collect_answers(self, role: str, cases: list[Question], job_id: str,
                        answers: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        alias = self.wait(role, 1800)['inference']['model']
        self.jobs[role]['model_alias'] = alias
        deadline = time.monotonic() + 3600
        request_path = self.output / (role + '-chat.json')
        answers = list(answers or [])
        scored = sorted((case for case in cases if case.split != 'train'), key=lambda case: case.split)
        with (self.output / (role + '-answers.jsonl')).open('x', encoding='utf-8') as stream:
            for record in answers:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            for case in scored[len(answers):]:
                self.spend()
                if time.monotonic() >= deadline:
                    raise TimeoutError('Inference scoring deadline reached')
                write_json(request_path, {'messages': messages(case), 'model': alias, 'temperature': 0,
                                          'max_tokens': 256, 'chat_template_kwargs': {'enable_thinking': False}})
                response = self.read(lambda: self.cli('job', 'chat', job_id, '--spec', str(request_path),
                                                      '--timeout-seconds', '90'), job_id)
                choice = response['choices'][0]
                answer = choice['message'].get('content')
                served_model = response['model']
                entry = self.jobs[role]
                if not isinstance(served_model, str) or not served_model:
                    raise RuntimeError(f'Inference did not identify its served model for {case.key}')
                if entry.setdefault('served_model', served_model) != served_model:
                    raise RuntimeError(f'Inference changed its served model for {case.key}')
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError(f'Inference returned no answer for {case.key} ({choice["finish_reason"]})')
                record = {'key': case.key, 'split': case.split, 'group': case.group, 'board': case.board,
                          'answer': answer, 'finish_reason': choice['finish_reason'],
                          'char_f1': char_f1(answer, case.answer)}
                answers.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
        self.release(role)
        return answers

    def prepare(self, cases: list[Question]) -> dict[str, Any]:
        shared = self.report['assets'].get('dataset')
        if shared is not None:
            return {key: shared[key] for key in ('uri', 'manifest_sha256', 'config', 'split')}
        manifest, files, checksum = write_training_data(self.output / 'dataset', cases, self.run_id)
        result = self.cli('dataset', 'create', '--file', str(manifest), '--directory', str(files),
                          '--wait', '--timeout', '300', timeout=330)
        return self.verify_training_data(self.owned_asset(result['asset']), checksum)

    def verify_training_data(self, dataset: dict[str, Any], checksum: str) -> dict[str, Any]:
        rows = self.cli('dataset', 'file', 'list', dataset['uri'])['items']
        if len(rows) != 1 or rows[0]['path'] != 'train/records.jsonl' or rows[0]['sha256'] != checksum:
            raise RuntimeError('Published train file does not match the generated data')
        path = self.output / 'verified-train.jsonl'
        self.cli('dataset', 'download', dataset['uri'], '--file-id', rows[0]['file_id'], '--output', str(path))
        verified = path.read_bytes()
        if digest(verified) != checksum or len(verified.splitlines()) != 60:
            raise RuntimeError('Downloaded train data does not match 60 fixed records')
        selection = {**dataset, 'config': 'default', 'split': 'train'}
        self.report['assets']['dataset'] = {**selection, 'sha256': checksum, 'rows': 60}
        self.save()
        return selection

    def recover_baseline(self, cases: list[Question]) -> list[dict[str, Any]]:
        baseline: Path = self.args.baseline_dir.resolve()
        previous = json.loads((baseline / 'report.json').read_text())
        for key in ('env', 'scope', 'base_url', 'model', 'model_revision', 'pcb_revision'):
            if previous[key] != self.report[key]:
                raise ValueError(f'Baseline run differs in {key}')
        for role in ('runner', 'inference'):
            if previous['assets'][role] != self.report['assets'][role]:
                raise ValueError(f'Baseline run used a different {role} asset')
        entry = previous['jobs']['base']
        if not entry['released']:
            raise ValueError('Baseline release did not complete')
        job = self.job(entry['job_id'])
        if (job['type'] != 'inference' or job['request_id'] != entry['request_id']
                or job['inference']['model'] != entry['model_alias']):
            raise ValueError('Baseline Job identity does not match its public record')
        self.jobs['base'] = {key: value for key, value in entry.items() if key != 'released'}
        self.release('base')
        raw = (baseline / 'base-answers.jsonl').read_bytes()
        answers = [json.loads(line) for line in raw.splitlines()]
        scored = sorted((case for case in cases if case.split != 'train'), key=lambda case: case.split)
        for case, record in zip(scored, answers, strict=True):
            if (any(record[key] != getattr(case, key) for key in ('key', 'split', 'group', 'board'))
                    or abs(record['char_f1'] - char_f1(record['answer'], case.answer)) > 1e-12):
                raise ValueError('Baseline answers do not match the fixed evaluation')
        self.report['gpu_image'] = previous['gpu_image']
        self.report['baseline'] = {'directory': str(baseline), 'answers_sha256': digest(raw)}
        (self.output / 'base-answers.jsonl').write_bytes(raw)
        return answers

    def train(self, dataset: dict[str, Any]) -> dict[str, Any]:
        budget = {} if self.args.max_cost_usd is None else {'budget': {
            'max_cost_usd': self.args.max_cost_usd if self.args.train_only else self.args.max_cost_usd / 2}}
        params = {'model': self.model, 'model_revision': self.model_revision, 'target_modules': ['q_proj', 'v_proj'],
                  'max_steps': self.args.max_steps, 'max_length': 2048, 'lora_rank': 16, 'learning_rate': 0.0002,
                  'timeout_seconds': 3600, 'max_retries': 0}
        if self.report['assets']['train']['uri'].startswith('envloop://recipes/envloop/train-sft@'):
            params.update(trainer=self.args.trainer or 'trl', lora_alpha=16,
                          gradient_checkpointing=True, lr_scheduler='constant')
            if params['trainer'] == 'swift':
                params.update(swift_model_type='qwen3_5', swift_template='qwen3_5')
        else:
            params['stop_on_loss_decrease'] = False
        job_id = self.submit('train', 'train', inputs={'train_dataset': dataset},
            params=params,
            repeat=1, outputs={'model': 'smoke/' + self.checkpoint_name, 'revision': self.run_id}, **budget)
        self.wait('train', 4500)
        self.release('train')
        checkpoints = list(self.pages('checkpoint', 'list', '--job-id', job_id))
        if len(checkpoints) != 1:
            raise RuntimeError('Expected one worker-published Checkpoint')
        checkpoint = checkpoints[0]
        details = checkpoint['details']
        producer = details['manifest']['producer']
        if producer['job_id'] != job_id or details['upload_actor'] != 'worker':
            raise RuntimeError('Checkpoint producer does not match the current Train Job')
        asset = self.owned_asset(checkpoint)
        receipt = self.cli('checkpoint', 'download', asset['uri'], '--output', str(self.output / 'checkpoint'), timeout=330)
        if receipt['verified'] is not True:
            raise RuntimeError('Checkpoint download verification failed')
        trials = list(self.pages('trial', 'list', '--job-id', job_id))
        if len(trials) != 1 or producer['trial_id'] != trials[0]['trial_id']:
            raise RuntimeError('Checkpoint producer does not match the current Trial')
        self.cli('trial', 'artifact', 'download', trials[0]['trial_id'], '--output', str(self.output / 'train-artifacts'), timeout=330)
        artifacts = self.output / 'train-artifacts'
        native = list(artifacts.rglob('native-metrics.jsonl'))
        if 'trainer' in params:
            metrics_path, = native
            loss = [dict(step=row['step'], loss=row['data']['loss'])
                    for row in map(json.loads, metrics_path.read_text().splitlines())]
            loss.sort(key=lambda row: row['step'])
            completion_path, = artifacts.rglob('completion.json')
            completion = json.loads(completion_path.read_text())
            engine = params['trainer']
            if not completion.get(engine + '_version') or completion.get('step') != self.args.max_steps:
                raise RuntimeError('The training receipt does not prove the requested engine and step')
            self.report['trainer_version'] = completion[engine + '_version']
        else:
            loss_path, = artifacts.rglob('loss.jsonl')
            loss = [json.loads(line) for line in loss_path.read_text().splitlines()]
        if ([row['step'] for row in loss] != list(range(1, self.args.max_steps + 1))
                or not all(math.isfinite(row['loss']) for row in loss)):
            raise RuntimeError(f'Expected {self.args.max_steps} finite step losses')
        self.report['assets']['checkpoint'] = asset
        self.report['training'] = {'steps': len(loss), 'first_loss': loss[0]['loss'], 'last_loss': loss[-1]['loss']}
        self.save()
        return asset

    def run(self, questions: list[Question]) -> None:
        self.preflight()
        if self.args.train_only:
            self.train(self.prepare(questions))
            self.spend(force=True)
            return
        base = self.recover_baseline(questions) if self.args.baseline_dir else self.evaluate('base', questions)
        self.report['base_scores'] = score_run(base)
        self.save()
        dataset = self.prepare(questions)
        checkpoint = self.train(dataset)
        lora = self.evaluate('lora', questions, checkpoint)
        base_scores, lora_scores = score_run(base), score_run(lora)
        for before, after in zip(base, lora, strict=True):
            if before['key'] != after['key']:
                raise RuntimeError('Evaluation responses are not paired by question')
        gain = lora_scores['eval']['overall'] - base_scores['eval']['overall']
        self.report['score'] = {'base': base_scores, 'lora': lora_scores, 'eval_delta': gain,
                                'target': 0.03, 'passed': gain >= 0.03 - 1e-12}
        write_json(self.output / 'paired-scores.json', [
            {'key': before['key'], 'split': before['split'], 'group': before['group'], 'board': before['board'],
             'base': before['char_f1'], 'lora': after['char_f1'], 'delta': after['char_f1'] - before['char_f1']}
            for before, after in zip(base, lora, strict=True)
        ])
        self.spend(force=True)
        if not self.report['score']['passed']:
            raise RuntimeError(f'Eval char F1 delta {gain:+.4f} missed the +0.03 threshold')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=('local', 'staging', 'prod'), default='staging')
    parser.add_argument('--base-url')
    parser.add_argument('--model', choices=MODELS, default='qwen38-27b')
    parser.add_argument('--trainer', choices=('trl', 'swift'))
    parser.add_argument('--image', help='Digest-pinned unified training and inference image')
    parser.add_argument('--max-steps', type=int, default=120)
    parser.add_argument('--train-only', action='store_true', help='Check training, the published adapter and GPU release')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('assets.toml'))
    parser.add_argument('--pcb-source', type=Path, default=ROOT / 'outputs/PCB-Bench')
    parser.add_argument('--cli', default=os.environ.get('EL', 'el'))
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/pcb-vlm-sft')
    parser.add_argument('--baseline-dir', type=Path)
    cost = parser.add_mutually_exclusive_group()
    cost.add_argument('--max-cost-usd', type=float, default=50)
    cost.add_argument('--no-cost-cap', action='store_const', const=None, dest='max_cost_usd')
    parser.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check API access and asset versions without submitting Jobs')
    args = parser.parse_args()
    if args.max_steps < 1 or (args.train_only and args.baseline_dir):
        parser.error('Use positive --max-steps and reserve --baseline-dir for full evaluation')
    if args.image and not re.fullmatch(r'[^@\s]+@sha256:[0-9a-f]{64}', args.image):
        parser.error('--image must be pinned by SHA-256 digest')
    if not (args.plan or args.check or args.confirm_paid):
        parser.error('GPU smoke requires --confirm-paid')
    if args.max_cost_usd is None:
        if args.env != 'local' or not args.confirm_paid:
            parser.error('--no-cost-cap requires --env local and --confirm-paid')
    elif not math.isfinite(args.max_cost_usd) or not 1 <= args.max_cost_usd <= 50:
        parser.error('--max-cost-usd must be in [1, 50]')
    if not args.check and not args.pcb_source.exists():
        raise SystemExit(f'PCB-Bench checkout is missing: {args.pcb_source}. Clone it at that path first.')
    questions: list[Question] = [] if args.check else load_questions(args.pcb_source.resolve())
    if args.plan:
        print(json.dumps({'pcb_revision': PCB_REVISION, 'boards': {split: sorted(boards) for split, boards in SPLITS.items()},
                          'questions': {split: sum(case.split == split for case in questions) for split in SPLITS}}))
        return 0
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(prefix='pcb-vlm-cli-') as home:
        smoke = Smoke(args, Path(home))
        smoke.save()
        try:
            if args.check:
                smoke.preflight()
                print(json.dumps(smoke.report['assets'], indent=2))
            else:
                smoke.run(questions)
            smoke.report['status'] = 'passed'
        except (Exception, KeyboardInterrupt) as error:
            smoke.report.update(status='failed', error_type=type(error).__name__,
                                error_code=getattr(error, 'code', None))
            if isinstance(error, (RuntimeError, TimeoutError, ValueError)) and not getattr(error, 'response', None):
                smoke.report['error'] = str(error)
            print('FAILED', type(error).__name__, getattr(error, 'code', None), smoke.report.get('error', ''), flush=True)
        finally:
            cleanup_errors = {}
            for role in reversed(smoke.jobs):
                try:
                    smoke.release(role)
                except Exception as error:
                    cleanup_errors[role] = type(error).__name__
            if cleanup_errors:
                smoke.report.update(status='failed', cleanup_errors=cleanup_errors)
            smoke.save()
    return 0 if smoke.report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
