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
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable
from uuid import uuid4

from envloop import Client
from envloop.http import RemoteError

ROOT = Path(__file__).resolve().parents[2]

PCB_SOURCE = 'https://github.com/digailab/PCB-Bench'
PCB_REVISION = '7a4e48505c3f80b107dd798ee9ff71898886f4a9'
PCB_TASK = 'Task2-Image-Text-QA_and_CQ_evaluation'
MODEL = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
RUNNER_URI = 'envloop://runners/envloop/bash@bb4796970afb34ea5b4b62eaca2bbbb8bca9c41f'
RECIPE_PATHS = {
    'train': ROOT / 'envloop_cookbook/recipes/pcb-vlm-sft/train',
    'inference': ROOT / 'envloop_cookbook/recipes/pcb-vlm-sft/inference',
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
NOT_FOUND = {'ASSET_NOT_FOUND', 'RESOURCE_NOT_FOUND', 'RUNNER_NOT_FOUND',
             'RECIPE_NOT_FOUND', 'CHECKPOINT_NOT_FOUND', 'MODEL_NOT_FOUND'}
IMAGE_PREFLIGHT_ERRORS = {'IMAGE_PULL_UNAUTHORIZED', 'IMAGE_METADATA_UNAVAILABLE', 'IMAGE_NOT_FOUND'}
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
        base_url = args.base_url or os.environ.get(prefix + 'BASE_URL') or os.environ.get('ENVLOOP_BASE_URL')
        api_key = os.environ.get(prefix + 'API_KEY') or os.environ.get('ENVLOOP_API_KEY')
        workspace_id = os.environ.get(prefix + 'WORKSPACE_ID') or os.environ.get('ENVLOOP_WORKSPACE_ID')
        project_id = os.environ.get(prefix + 'PROJECT_ID') or os.environ.get('ENVLOOP_PROJECT_ID')
        missing = [name for name, value in (('BASE_URL', base_url), ('API_KEY', api_key),
                                             ('WORKSPACE_ID', workspace_id), ('PROJECT_ID', project_id)) if not value]
        if missing:
            raise ValueError(f'Missing EnvLoop settings for {args.env}: {", ".join(missing)}')
        self.args = args
        self.output: Path = args.output.resolve()
        self.env = os.environ.copy()
        self.env.update({'ENVLOOP_HOME': str(home), 'ENVLOOP_BASE_URL': base_url,
                         'ENVLOOP_API_KEY': api_key, 'ENVLOOP_WORKSPACE_ID': workspace_id,
                         'ENVLOOP_PROJECT_ID': project_id})
        self.client: Any = Client.remote(base_url, api_key=api_key,
                                         workspace_id=workspace_id, project_id=project_id,
                                         timeout=90, config=False)
        self.owner = {'workspace_id': workspace_id, 'project_id': project_id}
        self.run_id = uuid4().hex
        self.jobs: dict[str, dict[str, Any]] = {}
        self.report: dict[str, Any] = {'status': 'running', 'env': args.env, 'scope': self.owner,
            'base_url': base_url, 'run_id': self.run_id, 'model': MODEL, 'pcb_source': PCB_SOURCE,
            'model_revision': MODEL_REVISION, 'pcb_revision': PCB_REVISION,
            'driver_revision': git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
            'jobs': self.jobs, 'commands': [], 'assets': {}, 'max_cost_usd': args.max_cost_usd}
        self.last_cost_check = 0.0

    def save(self) -> None:
        write_json(self.output / 'report.json', self.report)

    def cli(self, *args: str, source: Path | None = None, timeout: int = 180) -> Any:
        env = self.env.copy()
        if source is not None:
            env['GIT_WORK_TREE'] = str(source)
            env['GIT_DIR'] = git(source, 'rev-parse', '--absolute-git-dir').decode().strip()
        cli = str(self.args.cli)
        executable = cli if Path(cli).is_absolute() else shutil.which(cli)
        if executable is None:
            raise RuntimeError(f'EnvLoop CLI was not found: {cli}')
        command = [executable, *args, '--json']
        entry: dict[str, Any] = {'argv': command, 'returncode': None}
        self.report['commands'].append(entry)
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
            entry['returncode'] = result.returncode
            if result.returncode:
                raise CliError(args, result.stderr)
            return json.loads(result.stdout)
        finally:
            self.save()

    def owned_asset(self, asset: dict[str, Any]) -> dict[str, Any]:
        if asset['status'] != 'ready' or asset['owner'] != self.owner:
            raise RuntimeError('Expected a ready asset in the smoke project')
        return {key: asset[key] for key in ('uri', 'manifest_sha256')}

    def preflight(self) -> None:
        from envloop_chat.client import require_dependencies

        require_dependencies()
        result = self.cli('auth', 'status', '--check')
        if result['check'] != 'access_confirmed':
            raise RuntimeError('Public API authentication failed')

    def publish(self) -> None:
        from envloop_asset.recipe_packages import recipe_package

        cookbook_revision = git(ROOT, 'rev-parse', 'HEAD').decode().strip()
        self.report['sources'] = {'cookbook': cookbook_revision,
                                  'engine_source': 'envloop-recipe@75f5b0cd8a17eb863c2fb32320fbcfcee99e7ec2'}
        row = self.client.runners.get(RUNNER_URI)
        if row['status'] != 'ready' or row.get('native_ready') is not True:
            raise RuntimeError(f'The pinned Bash Runner is not ready: {RUNNER_URI}')
        self.report['assets']['runner'] = f"{row['name']}@{row['revision']}"
        for role, path in RECIPE_PATHS.items():
            package = recipe_package(path, cookbook_revision)
            uri = package['uri']
            try:
                result = self.client.recipes.get(uri)
            except Exception as error:
                if getattr(error, 'code', None) not in NOT_FOUND:
                    raise
                result = self.cli('recipe', 'create', '--directory', str(path), '--revision', cookbook_revision,
                                  '--visibility', 'private', '--wait', '--timeout', '300', source=ROOT, timeout=330)
            asset = self.owned_asset(result['asset'])
            if asset['uri'] != uri or asset['manifest_sha256'] != package['manifest_sha256']:
                raise RuntimeError('Recipe publication returned the wrong immutable content')
            self.report['assets'][role] = asset
        self.save()

    def read(self, method: Callable[[str], dict[str, Any]], identifier: str) -> dict[str, Any]:
        for delay in (2, 5, 10, 15, 15, 0):
            try:
                return method(identifier)
            except RemoteError as error:
                if not delay or error.code not in TRANSIENT_READ_ERRORS:
                    raise
                self.report.setdefault('read_retries', []).append({
                    'id': identifier, 'code': error.code, 'request_id': error.request_id,
                })
                self.save()
                time.sleep(delay)
        raise AssertionError('Read retry schedule ended without a result')

    def spend(self, force: bool = False) -> None:
        if not force and time.monotonic() - self.last_cost_check < 45:
            return
        self.last_cost_check = time.monotonic()
        costs: dict[str, float] = {}
        for role, record in self.jobs.items():
            if 'job_id' not in record:
                continue
            job = self.read(self.client.jobs.status, record['job_id'])
            billing = (job.get('inference') or {}).get('estimated_cost') or job.get('cost') or {}
            total = float(billing.get('total_usd') or 0)
            if not math.isfinite(total) or total < 0:
                raise ValueError('Invalid public Job cost')
            costs[role] = total
        self.report['observed_costs_usd'] = costs
        self.save()
        if sum(costs.values()) >= self.args.max_cost_usd * 0.9:
            raise RuntimeError('Observed spend reached the stop threshold')

    def submit(self, role: str, kind: str, **fields: Any) -> str:
        self.spend(force=True)
        assets = self.report['assets']
        spec = {'schema': 'envloop.job/v2', 'type': kind, 'name': 'pcb-vlm-' + role,
                'runner': assets['runner'], 'recipe': assets[kind]['uri'].removeprefix('envloop://recipes/'),
                'resources': RESOURCES, **fields}
        request_id = f'pcb-vlm-{role}-{self.run_id}'
        resolved = self.client.jobs.resolve({'spec': spec})
        frozen = resolved['spec']
        image = frozen['params']['image']
        if '@sha256:' not in image or frozen['resources']['gpus'] != 1:
            raise RuntimeError('Expected a digest-pinned one-GPU Job')
        if self.report.setdefault('gpu_image', image) != image:
            raise RuntimeError('The training and inference images differ')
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
            job = self.read(self.client.jobs.status, entry['job_id'])
            detail = job.get('inference') or job.get('training') or {}
            state = (job['status'], detail.get('service_status'), detail.get('error_code') or job.get('error'))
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
            matches = [job['job_id'] for job in self.pages(self.client.jobs.list, type=entry['type'])
                       if job.get('request_id') == entry['request_id']]
            if len(matches) != 1:
                raise RuntimeError(f'Unable to confirm submission outcome for {role}')
            entry['job_id'] = matches[0]
        job_id = entry['job_id']
        before = self.read(self.client.jobs.status, job_id)
        if before['status'] not in TERMINAL:
            self.client.jobs.stop(job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            job = self.read(self.client.jobs.status, job_id)
            operation = None
            if entry['type'] == 'train':
                released = (job.get('training') or {}).get('cleanup_confirmed') is True
            else:
                detail = job.get('inference') or {}
                replicas = detail.get('replicas') or {}
                operation_id = detail.get('cleanup_operation_id')
                operation = self.read(self.client.operations.get, operation_id) if operation_id else None
                cost = detail.get('estimated_cost') or {}
                not_allocated = (job['status'] == 'failed' and detail.get('error_code') in IMAGE_PREFLIGHT_ERRORS
                                 and cost.get('complete') is True and cost.get('billable_seconds') == 0)
                operation_released = operation and operation['status'] == 'SUCCEEDED' and not operation.get('errors')
                released = (detail.get('cleanup_confirmed') is True and detail.get('service_status') == 'DELETED'
                            and replicas.get('active') == replicas.get('ready') == 0
                            and (operation_released or not_allocated))
            if job['status'] in TERMINAL and released:
                entry['released'] = True
                entry['cleanup_operation_id'] = operation.get('operation_id') if operation else None
                write_json(self.output / (role + '-release.json'), {'job': job, 'operation': operation})
                self.save()
                print('RELEASED', role, flush=True)
                return
            time.sleep(5)
        raise TimeoutError(f'Release not confirmed for {role}')

    @staticmethod
    def pages(method: Any, **params: Any) -> Iterator[dict[str, Any]]:
        cursor = None
        while True:
            result = method(**params, **({'cursor': cursor} if cursor else {}))
            yield from result['items']
            cursor = result.get('next_cursor')
            if not cursor:
                return

    def evaluate(self, role: str, cases: list[Question], checkpoint: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        job_id = self.submit(role, 'inference', inputs={'checkpoint': checkpoint} if checkpoint else {},
                             scaling={'min_replicas': 1, 'max_replicas': 1})
        return self.collect_answers(role, cases, job_id)

    def collect_answers(self, role: str, cases: list[Question], job_id: str,
                        answers: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        alias = self.wait(role, 1800)['inference']['model']
        self.jobs[role]['model_alias'] = alias
        deadline = time.monotonic() + 2400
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
                response = self.read(lambda identifier: self.client.jobs.chat(
                    identifier, messages=messages(case), model=alias, temperature=0,
                    max_tokens=256, chat_template_kwargs={'enable_thinking': False},
                ), job_id)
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
        manifest, files, checksum = write_training_data(self.output / 'dataset', cases, self.run_id)
        result = self.cli('dataset', 'create', '--file', str(manifest), '--directory', str(files),
                          '--wait', '--timeout', '300', timeout=330)
        dataset = self.owned_asset(result['asset'])
        rows = self.cli('dataset', 'file', 'list', dataset['uri'])['items']
        if len(rows) != 1 or rows[0]['path'] != 'train/records.jsonl' or rows[0]['sha256'] != checksum:
            raise RuntimeError('Published train file does not match the generated data')
        path = self.output / 'verified-train.jsonl'
        self.cli('dataset', 'download', dataset['uri'], '--file-id', rows[0]['file_id'], '--output', str(path))
        verified = path.read_bytes()
        if digest(verified) != checksum or len(verified.splitlines()) != 60:
            raise RuntimeError('Downloaded train data does not match 60 fixed records')
        self.report['assets']['dataset'] = {**dataset, 'sha256': checksum, 'rows': 60}
        self.save()
        return {**dataset, 'config': 'default', 'split': 'train'}

    def recover_baseline(self, cases: list[Question]) -> list[dict[str, Any]]:
        baseline: Path = self.args.baseline_dir.resolve()
        previous = json.loads((baseline / 'report.json').read_text())
        for key in ('env', 'scope', 'base_url', 'model', 'model_revision', 'pcb_revision', 'sources'):
            if previous[key] != self.report[key]:
                raise ValueError(f'Baseline run differs in {key}')
        for role in ('runner', 'inference'):
            if previous['assets'][role] != self.report['assets'][role]:
                raise ValueError(f'Baseline run used a different {role} asset')
        entry = previous['jobs']['base']
        if not entry['released']:
            raise ValueError('Baseline release did not complete')
        job = self.read(self.client.jobs.status, entry['job_id'])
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
        job_id = self.submit('train', 'train', inputs={'train_dataset': dataset},
            params={'model': MODEL, 'model_revision': MODEL_REVISION, 'target_modules': ['q_proj', 'v_proj'],
                    'max_steps': 120, 'max_length': 2048, 'lora_rank': 16, 'learning_rate': 0.0002,
                    'stop_on_loss_decrease': False, 'timeout_seconds': 3600, 'max_retries': 0},
            repeat=1, budget={'max_cost_usd': self.args.max_cost_usd / 2},
            outputs={'model': 'smoke/pcb-task2-qwen38', 'revision': self.run_id})
        self.wait('train', 4500)
        self.release('train')
        checkpoints = list(self.pages(self.client.checkpoints.list, job_id=job_id))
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
        trials = list(self.pages(self.client.trials.list, job_id=job_id))
        if len(trials) != 1 or producer['trial_id'] != trials[0]['trial_id']:
            raise RuntimeError('Checkpoint producer does not match the current Trial')
        self.cli('trial', 'artifact', 'download', trials[0]['trial_id'], '--output', str(self.output / 'train-artifacts'), timeout=330)
        loss_path, = (self.output / 'train-artifacts').rglob('loss.jsonl')
        loss = [json.loads(line) for line in loss_path.read_text().splitlines()]
        if ([row['step'] for row in loss] != list(range(1, 121))
                or not all(math.isfinite(row['loss']) for row in loss)):
            raise RuntimeError('Expected 120 finite step losses')
        self.report['assets']['checkpoint'] = asset
        self.report['training'] = {'steps': len(loss), 'first_loss': loss[0]['loss'], 'last_loss': loss[-1]['loss']}
        self.save()
        return asset

    def run(self, questions: list[Question]) -> None:
        self.preflight()
        self.publish()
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
    parser.add_argument('--env', choices=('local', 'staging'), default='staging')
    parser.add_argument('--base-url')
    parser.add_argument('--pcb-source', type=Path, default=ROOT / 'outputs/PCB-Bench')
    parser.add_argument('--cli', type=Path, default=Path(sys.executable).with_name('el'))
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/pcb-vlm-sft')
    parser.add_argument('--baseline-dir', type=Path)
    parser.add_argument('--max-cost-usd', type=float, default=50)
    parser.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if not args.plan and not args.confirm_paid:
        parser.error('GPU smoke requires --confirm-paid')
    if not math.isfinite(args.max_cost_usd) or not 1 <= args.max_cost_usd <= 50:
        parser.error('--max-cost-usd must be in [1, 50]')
    if not args.pcb_source.exists():
        raise SystemExit(f'PCB-Bench checkout is missing: {args.pcb_source}. Clone it at that path first.')
    questions = load_questions(args.pcb_source.resolve())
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
            smoke.run(questions)
            smoke.report['status'] = 'passed'
        except (Exception, KeyboardInterrupt) as error:
            smoke.report.update(status='failed', error_type=type(error).__name__,
                                error_code=getattr(error, 'code', None))
            if isinstance(error, (RuntimeError, TimeoutError)) and not getattr(error, 'response', None):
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
