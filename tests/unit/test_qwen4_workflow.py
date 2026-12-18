"""External configuration and last-Checkpoint handoff with synthetic assets."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

TASK = Path(__file__).resolve().parents[2] / 'tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm'
spec = importlib.util.spec_from_file_location('qwen4_configure', TASK / 'solution/configure.py')
assert spec is not None and spec.loader is not None
configure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configure)
sys.path.insert(0, str(TASK / 'solution'))
try:
    run_spec = importlib.util.spec_from_file_location('qwen4_run', TASK / 'solution/run.py')
    assert run_spec is not None and run_spec.loader is not None
    run = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run)
finally:
    sys.path.pop(0)


@pytest.fixture
def workflow():
    config = json.loads((TASK / 'environment/workflow.example.json').read_text())
    config['run_id'] = 'synthetic-run-1'
    config['runner'] = 'envloop/bash@' + '1' * 40
    config['train']['recipe'] = 'envloop/train-qwen4-35b-a3b-lora-sft-swift@' + '2' * 64
    config['inference']['recipe'] = 'envloop/inference-qwen4-35b-a3b-vllm@' + '3' * 64
    config['train']['outputs']['model'] = 'example/adapter'
    config['train']['inputs']['train_dataset'] = {
        'uri': 'envloop://datasets/example/custom@v1', 'manifest_sha256': 'a' * 64,
        'config': 'images', 'split': 'custom_train',
    }
    return config


def checkpoint(step):
    return {
        'uri': f'envloop://model/example/adapter@v1/checkpoint-{step}',
        'manifest_sha256': 'b' * 64, 'status': 'ready',
        'details': {'job_id': 'job_synthetic', 'native_ready': True, 'durable': True,
                    'weights_available': True, 'manifest': {
                        'producer': {'job_id': 'job_synthetic', 'trial_id': 'trial_synthetic'},
                        'metadata': {'checkpoint': {'step': step}}}},
    }


def test_external_dataset_and_training_parameters(workflow):
    workflow['train']['inputs']['eval_dataset'] = {
        **workflow['train']['inputs']['train_dataset'], 'split': 'custom_dev'}
    workflow['train']['params'] = {'max_steps': 12, 'max_length': 8192}
    workflow['train']['resources'] = {'cpus': 40}
    requests = configure.render_requests(workflow, TASK / 'environment')
    assert set(requests) == {'train-request.json'}
    train = requests['train-request.json']['spec']
    assert train['inputs'] == workflow['train']['inputs']
    assert train['params']['max_steps'] == 12 and train['params']['max_length'] == 8192
    assert train['params']['max_retries'] == 0
    assert train['resources']['cpus'] == 40 and train['resources']['gpus'] == 2
    assert train['outputs'] == {'model': 'example/adapter', 'revision': 'synthetic-run-1'}
    second = deepcopy(workflow)
    second['train']['inputs']['train_dataset']['uri'] = 'envloop://datasets/example/other@v2'
    assert configure.render_requests(second, TASK / 'environment')['train-request.json']['spec']['inputs'] != train['inputs']


def test_last_checkpoint_is_selected_by_numeric_step_and_pinned(workflow):
    selected = configure.last_checkpoint([checkpoint(9), checkpoint(120), checkpoint(20)], 'job_synthetic')
    requests = configure.render_requests(workflow, TASK / 'environment', selected)
    inference = requests['inference-request.json']['spec']
    assert inference['inputs'] == {'checkpoint': {'uri': checkpoint(120)['uri'], 'manifest_sha256': 'b' * 64}}
    assert set(requests) == {'train-request.json', 'inference-request.json'}
    workflow['train']['params']['lora_rank'] = 32
    workflow['inference']['params'].pop('max_lora_rank', None)
    assert configure.render_requests(workflow, TASK / 'environment', selected)['inference-request.json']['spec']['params']['max_lora_rank'] == 32


@pytest.mark.parametrize('change', ['foreign', 'missing_step', 'unready', 'duplicate', 'empty', 'digest'])
def test_invalid_last_checkpoint_never_falls_back(change):
    items = [checkpoint(9), checkpoint(120)]
    last = items[-1]
    if change == 'foreign':
        last['details']['manifest']['producer']['job_id'] = 'job_other'
    elif change == 'missing_step':
        del last['details']['manifest']['metadata']['checkpoint']['step']
    elif change == 'unready':
        last['details']['native_ready'] = False
    elif change == 'duplicate':
        items.append(deepcopy(last))
    elif change == 'digest':
        last['manifest_sha256'] = 'bad'
    else:
        items = []
    with pytest.raises(ValueError):
        configure.last_checkpoint(items, 'job_synthetic')


def test_explicit_null_removes_inherited_job_budgets(workflow):
    workflow['train']['budget'] = None
    workflow['inference']['budget'] = None
    selected = configure.last_checkpoint([checkpoint(120)], 'job_synthetic')
    requests = configure.render_requests(workflow, TASK / 'environment', selected)
    assert all('budget' not in request['spec'] for request in requests.values())


@pytest.mark.parametrize('change', ['missing_dataset', 'bad_digest', 'empty_split', 'typo', 'negative_budget', 'nan_budget'])
def test_invalid_external_configuration_is_rejected(workflow, change):
    if change == 'missing_dataset':
        del workflow['train']['inputs']
    elif change == 'bad_digest':
        workflow['train']['inputs']['train_dataset']['manifest_sha256'] = 'wrong'
    elif change == 'empty_split':
        workflow['train']['inputs']['train_dataset']['split'] = ''
    elif change == 'typo':
        workflow['train']['param'] = {'max_steps': 100}
    else:
        workflow['inference']['budget']['max_cost_usd'] = -1 if change == 'negative_budget' else float('nan')
    with pytest.raises(ValueError):
        configure.render_requests(workflow, TASK / 'environment')


def test_configure_cli_checks_pagination_and_does_not_overwrite(workflow, tmp_path):
    settings = tmp_path / 'workflow.json'
    settings.write_text(json.dumps(workflow))
    output = tmp_path / 'requests'
    checkpoints = tmp_path / 'checkpoints.json'
    checkpoints.write_text(json.dumps({'items': [checkpoint(120)], 'next_cursor': 'more'}))
    command = [sys.executable, '-I', str(TASK / 'solution/configure.py'), '--config', str(settings),
               '--output', str(output), '--checkpoints', str(checkpoints), '--train-job-id', 'job_synthetic']
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and 'all Checkpoint pages' in result.stderr
    assert not output.exists()
    checkpoints.write_text(json.dumps({'items': [checkpoint(120)], 'next_cursor': None}))
    subprocess.run(command, check=True, capture_output=True, text=True)
    original = (output / 'inference-request.json').read_bytes()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and (output / 'inference-request.json').read_bytes() == original


class FakeRunner:
    def __init__(self, failure=None):
        self.failure = failure
        self.submitted = []
        self.released = []
        self.requests = []

    def confirm_access(self):
        return {'check': 'access_confirmed'}

    def find_job(self, kind, request_id):
        return 'job_inference' if self.failure == 'lost_reply' and kind in self.submitted else None

    def run(self, *args):
        if args[:2] == ('job', 'resolve'):
            request = json.loads(Path(args[3]).read_text())
            assert set(request) <= {'spec', 'overrides'}
            assert request['spec']['schema'] == 'envloop.job/v2'
            return {'valid': True}
        assert args[:2] == ('job', 'submit')
        kind = args[3]
        request = json.loads(Path(args[5]).read_text())
        assert request['request_id'] == request['spec']['name']
        self.requests.append(request)
        self.submitted.append(kind)
        if self.failure == 'lost_reply' and kind == 'inference':
            raise TimeoutError('synthetic lost submission reply')
        return {'job_id': 'job_synthetic' if kind == 'train' else 'job_inference'}

    def wait_job(self, job_id, timeout, **options):
        assert job_id == 'job_synthetic' and options['require_training_cleanup'] is True
        return {'job_id': job_id, 'status': 'failed' if self.failure == 'train' else 'completed',
                'training': {'cleanup_confirmed': True}}

    def pages(self, *args):
        assert args == ('checkpoint', 'list', '--job-id', 'job_synthetic')
        return iter([checkpoint(9), checkpoint(120)])

    def wait_inference_ready(self, job_id, timeout):
        if self.failure == 'startup':
            raise TimeoutError('synthetic startup timeout')
        binding = configure.last_checkpoint([checkpoint(120)], 'job_synthetic')
        if self.failure == 'wrong_binding':
            binding = configure.last_checkpoint([checkpoint(9)], 'job_synthetic')
        return {'service_status': 'READY', 'model': 'example/adapter', 'base_url': '/v1/jobs/job_inference/inference',
                'inputs': {'checkpoint': binding}}

    def stop_and_confirm_release(self, job_id, kind):
        self.released.append((kind, job_id))
        return {'job_id': job_id, 'cleanup_confirmed': True}


def test_inline_workflow_reaches_live_platform_orchestration(workflow, tmp_path, monkeypatch):
    import rsi_cookbook.cli

    runner = FakeRunner()
    output = tmp_path / 'live'
    monkeypatch.setenv('RSI_WORKFLOW_JSON', json.dumps(workflow))
    monkeypatch.setattr(sys, 'argv', ['run.py', '--execute', '--output', str(output)])
    monkeypatch.setattr(rsi_cookbook.cli, 'resolve_envloop_env', lambda *args, **kwargs: {})
    monkeypatch.setattr(rsi_cookbook.cli, 'ElRunner', lambda **kwargs: runner)
    run.main()
    assert runner.submitted == ['train', 'inference']
    assert runner.requests[0]['spec']['inputs'] == workflow['train']['inputs']
    assert json.loads((output / 'report.json').read_text())['status'] == 'ready'


@pytest.mark.parametrize('diagnostic_write_fails', [False, True])
def test_cli_failure_keeps_diagnostics_and_still_releases_train(workflow, tmp_path, monkeypatch,
                                                               diagnostic_write_fails):
    from rsi_cookbook.cli import ElCommandError

    class QueryFailure(FakeRunner):
        def wait_job(self, job_id, timeout, **options):
            raise ElCommandError('synthetic query failure', code='PERMISSION_DENIED', status_code=403,
                                 stderr='Error: PERMISSION_DENIED\n  HTTP 403\n')

    runner = QueryFailure()
    write_json = run.write_json

    def write_report(path, value):
        if diagnostic_write_fails and path.name == 'cli-error.json':
            raise OSError('synthetic diagnostic storage failure')
        write_json(path, value)

    monkeypatch.setattr(run, 'write_json', write_report)
    with pytest.raises(ElCommandError):
        run.execute(workflow, TASK / 'environment', tmp_path, runner, 120, 120)
    diagnostic = tmp_path / 'cli-error.json'
    if diagnostic_write_fails:
        assert not diagnostic.exists()
        assert json.loads((tmp_path / 'report.json').read_text())['cleanup_errors'] == ['CLI diagnostic write failed']
    else:
        assert json.loads(diagnostic.read_text()) == {
            'exception_type': 'ElCommandError', 'message': 'synthetic query failure',
            'code': 'PERMISSION_DENIED', 'http_status': 403, 'stderr': 'Error: PERMISSION_DENIED\n  HTTP 403\n'}
        assert diagnostic.stat().st_mode & 0o777 == 0o600
    assert runner.released == [('train', 'job_synthetic')]
    assert runner.submitted == ['train']


def test_ambiguous_workflow_fails_before_platform_writes(workflow, tmp_path, monkeypatch):
    monkeypatch.setenv('RSI_WORKFLOW_JSON', json.dumps(workflow))
    output = tmp_path / 'live'
    monkeypatch.setattr(sys, 'argv', ['run.py', '--execute', '--config', str(tmp_path / 'absent.json'),
                                    '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2 and not output.exists()


def test_oracle_delivers_inline_workflow_without_exposing_it_in_arguments(workflow, tmp_path):
    executables = tmp_path / 'bin'
    executables.mkdir()
    capture = tmp_path / 'arguments.json'
    python = executables / 'python3'
    python.write_text(f'#!{sys.executable}\nimport json, os, sys\n'
                      'from pathlib import Path\n'
                      'Path(os.environ["CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\n'
                      'assert json.loads(os.environ["RSI_WORKFLOW_JSON"])["run_id"]\n')
    python.chmod(0o700)
    environment = {**os.environ, 'PATH': str(executables) + os.pathsep + os.environ.get('PATH', ''),
                   'RSI_WORKFLOW_JSON': json.dumps(workflow), 'RSI_OUTPUT_DIR': str(tmp_path / 'output'),
                   'RSI_ENV_DIR': str(TASK / 'environment'), 'CAPTURE': str(capture)}
    environment.pop('RSI_WORKFLOW_CONFIG', None)
    subprocess.run(['bash', str(TASK / 'solution/solve.sh')], env=environment, check=True)
    arguments = json.loads(capture.read_text())
    assert arguments[1] == str(TASK / 'solution/run.py') and '--execute' in arguments
    assert '--config' not in arguments and json.dumps(workflow) not in arguments


def test_live_orchestration_hands_off_last_checkpoint_without_evaluation(workflow, tmp_path):
    runner = FakeRunner()
    service = run.execute(workflow, TASK / 'environment', tmp_path, runner, 60, 60)
    assert runner.submitted == ['train', 'inference'] and not runner.released
    assert service['checkpoint']['uri'].endswith('/checkpoint-120')
    assert runner.requests[-1]['spec']['inputs'] == {'checkpoint': service['checkpoint']}
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['status'] == 'ready' and 'score' not in report
    assert json.loads((tmp_path / 'service.json').read_text()) == service


@pytest.mark.parametrize('failure', ['train', 'startup', 'wrong_binding', 'lost_reply'])
def test_failed_execution_releases_only_its_owned_jobs(workflow, tmp_path, failure):
    runner = FakeRunner(failure)
    with pytest.raises((RuntimeError, TimeoutError)):
        run.execute(workflow, TASK / 'environment', tmp_path, runner, 60, 60)
    assert runner.released[-1] == ('train', 'job_synthetic')
    if failure == 'train':
        assert runner.submitted == ['train']
    else:
        assert runner.released[0] == ('inference', 'job_inference')
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['status'] == 'failed' and report['cleanup_errors'] == []
    assert not (tmp_path / 'service.json').exists()
