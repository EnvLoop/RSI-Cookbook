"""Acceptance uses independent public Job metrics and service reads."""
from __future__ import annotations

import base64
import importlib.util
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK = Path(__file__).resolve().parents[2] / 'tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm'
spec = importlib.util.spec_from_file_location('qwen4_acceptance', TASK / 'tests/verify.py')
assert spec is not None and spec.loader is not None
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
spec_reader = importlib.util.spec_from_file_location('qwen4_spec_reader', TASK / 'tests/read_spec.py')
assert spec_reader is not None and spec_reader.loader is not None
read_spec = importlib.util.module_from_spec(spec_reader)
spec_reader.loader.exec_module(read_spec)
POLICY = json.loads((TASK / 'tests/loss_policy.json').read_text())


def metrics(losses=(1.0, 1.1, 1.2, 0.7, 0.8, 0.9)):
    return {'job_id': 'job_train', 'available': True, 'truncated': False, 'loss': {'per_step': [
        {'step': step, 'loss': loss, 'trial_id': 'trial_train', 'run_id': 'run_synthetic'}
        for step, loss in enumerate(losses, start=1)]}}


def test_loss_uses_sorted_disjoint_window_medians_and_tolerates_noise():
    value = metrics((1.0, 9.0, 1.1, 0.7, 8.0, 0.8))
    value['loss']['per_step'].reverse()
    result = verifier.loss_reduction(value, POLICY, 6, 'trial_train')
    assert result['early_steps'] == [1, 2, 3] and result['late_steps'] == [4, 5, 6]
    assert result['initial_median'] == 1.1 and result['final_median'] == 0.8
    assert result['relative_drop'] == pytest.approx(0.3 / 1.1)


def test_loss_accepts_exact_relative_boundary():
    result = verifier.loss_reduction(metrics((1, 1, 1, 0.9, 0.9, 0.9)), POLICY, 6, 'trial_train')
    assert result['relative_drop'] == pytest.approx(0.1)


@pytest.mark.parametrize('losses', [
    (1, 1, 1, 1, 1, 1), (1, 1, 1, 1.1, 1.1, 1.1),
    (1, 1, 1, 0.95, 0.95, 0.95), (0.02, 0.02, 0.02, 0.015, 0.015, 0.015),
    (0, 0, 0, 0, 0, 0), (1, 0.9, 0.8, 0.7, 0.6),
])
def test_loss_requires_both_thresholds_and_enough_distinct_steps(losses):
    with pytest.raises(ValueError):
        verifier.loss_reduction(metrics(losses), POLICY, 6, 'trial_train')


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -1, True, '0.8', 10 ** 400])
def test_loss_rejects_invalid_numeric_values(invalid):
    value = metrics()
    value['loss']['per_step'][0]['loss'] = invalid
    with pytest.raises(ValueError, match='finite'):
        verifier.loss_reduction(value, POLICY, 6, 'trial_train')


@pytest.mark.parametrize('field,value', [('available', False), ('truncated', True)])
def test_loss_requires_complete_platform_metrics(field, value):
    payload = metrics()
    payload[field] = value
    with pytest.raises(ValueError, match='Complete public'):
        verifier.loss_reduction(payload, POLICY, 6, 'trial_train')


@pytest.mark.parametrize('change', ['step', 'trial_id', 'run_id', 'model_id', 'writer_id', 'duplicate'])
def test_loss_rejects_foreign_streams_steps_and_conflicting_duplicates(change):
    value = metrics()
    points = value['loss']['per_step']
    if change == 'duplicate':
        points.append({**points[0], 'loss': 9.0})
    else:
        points[-1][change] = 7 if change == 'step' else 'other'
    with pytest.raises(ValueError):
        verifier.loss_reduction(value, POLICY, 6, 'trial_train')


def test_duplicate_observations_do_not_inflate_step_count():
    value = metrics((1, 0.9, 0.8))
    value['loss']['per_step'] *= 3
    with pytest.raises(ValueError, match='Insufficient distinct'):
        verifier.loss_reduction(value, POLICY, 6, 'trial_train')


@pytest.mark.parametrize('policy', [
    {**POLICY, 'window_size': 2}, {**POLICY, 'window_size': True},
    {**POLICY, 'min_relative_drop': 0}, {**POLICY, 'min_absolute_drop': -1},
    {**POLICY, 'min_relative_drop': float('nan')}, {**POLICY, 'min_relative_drop': 2},
    {**POLICY, 'extra': 1},
])
def test_loss_policy_cannot_disable_gate(policy):
    with pytest.raises(ValueError):
        verifier.loss_reduction(metrics(), policy, 6, 'trial_train')


class PublicFixture:
    def __init__(self, output):
        self.workflow = {
            'run_id': 'synthetic', 'runner': 'envloop/bash@' + '1' * 40,
            'train': {'recipe': 'envloop/train-qwen4@' + '2' * 64,
                      'inputs': {'train_dataset': {'uri': 'envloop://datasets/example/images@v1',
                                'manifest_sha256': 'a' * 64, 'config': 'default', 'split': 'train'}},
                      'params': {'max_steps': 6}, 'outputs': {'model': 'example/adapter'}},
            'inference': {'recipe': 'envloop/inference-qwen4@' + '3' * 64, 'params': {'max_model_len': 4096}},
        }
        self.checkpoint = {'uri': 'envloop://model/example/adapter@synthetic/checkpoint-6', 'manifest_sha256': 'b' * 64}
        self.items = [{**self.checkpoint, 'status': 'ready', 'details': {
            'job_id': 'job_train', 'native_ready': True, 'durable': True, 'weights_available': True,
            'manifest': {'producer': {'job_id': 'job_train', 'trial_id': 'trial_train'},
                         'metadata': {'checkpoint': {'step': 6}}}}}]
        self.service = {'job_id': 'job_inference', 'train_job_id': 'job_train', 'model': 'example/adapter',
                        'base_url': '/v1/jobs/job_inference/inference', 'checkpoint': self.checkpoint}
        self.jobs = {
            'job_train': {'job_id': 'job_train', 'type': 'train', 'status': 'completed',
                          'training': {'cleanup_confirmed': True}},
            'job_inference': {'job_id': 'job_inference', 'type': 'inference', 'status': 'running',
                              'inference': {'service_status': 'READY', 'inputs': {'checkpoint': self.checkpoint},
                                            'model': self.service['model'], 'base_url': self.service['base_url']}},
        }
        self.specs = {}
        for kind in ('train', 'inference'):
            configuration = {'type': kind, 'runner': self.workflow['runner'], **deepcopy(self.workflow[kind])}
            if kind == 'train':
                configuration['outputs']['revision'] = self.workflow['run_id']
            else:
                configuration['inputs'] = {'checkpoint': self.checkpoint}
            job_id = 'job_' + kind
            self.specs[job_id] = {'job_id': job_id, 'request_id': 'qwen4-synthetic-' + kind, 'spec': configuration}
        self.metrics = metrics()
        self.response = {'model': self.service['model'], 'choices': [{'message': {'content': 'A white image.'}}]}
        self.calls = []
        self.probes = 0
        (output / 'report.json').write_text(json.dumps({'mode': 'live', 'status': 'ready',
            'jobs': {'train': 'job_train', 'inference': 'job_inference'}}))
        (output / 'service.json').write_text(json.dumps(self.service))

    def run(self, *arguments):
        self.calls.append(arguments)
        if arguments == ('job', 'metrics', 'job_train'):
            return self.metrics
        assert arguments[:2] == ('job', 'get')
        return self.jobs[arguments[2]]

    def spec(self, job_id):
        return self.specs[job_id]

    def checkpoints(self, job_id):
        assert job_id == 'job_train'
        return self.items

    def probe(self, job_id, model):
        assert job_id == 'job_inference' and model == self.service['model']
        self.probes += 1
        return self.response


def test_live_success_uses_independent_platform_metrics_and_rechecks_ready(tmp_path):
    reader = PublicFixture(tmp_path)
    (tmp_path / 'metrics.json').write_text(json.dumps(metrics((1, 1, 1, 1, 1, 1))))
    result = verifier.verify_live(tmp_path, reader.workflow, POLICY, reader)
    assert ('job', 'metrics', 'job_train') in reader.calls
    assert reader.calls.count(('job', 'get', 'job_inference')) == 2
    assert result['loss']['relative_drop'] == pytest.approx(0.3 / 1.1)
    assert result['multimodal_response_received'] is True and reader.probes == 1


@pytest.mark.parametrize('failure', [
    'flat_loss', 'foreign_metrics', 'train_failed', 'resources_active', 'wrong_dataset', 'wrong_params',
    'wrong_request', 'last_not_ready', 'wrong_checkpoint', 'not_ready', 'empty_response', 'wrong_model',
])
def test_live_failures_cannot_be_overridden_by_candidate_receipts(tmp_path, failure):
    reader = PublicFixture(tmp_path)
    (tmp_path / 'metrics.json').write_text(json.dumps(metrics()))
    if failure == 'flat_loss':
        reader.metrics = metrics((1, 1, 1, 1, 1, 1))
    elif failure == 'foreign_metrics':
        reader.metrics['job_id'] = 'job_other'
    elif failure == 'train_failed':
        reader.jobs['job_train']['status'] = 'failed'
    elif failure == 'resources_active':
        reader.jobs['job_train']['training']['cleanup_confirmed'] = False
    elif failure == 'wrong_dataset':
        reader.specs['job_train']['spec']['inputs']['train_dataset']['split'] = 'other'
    elif failure == 'wrong_params':
        reader.specs['job_train']['spec']['params']['max_steps'] = 2
    elif failure == 'wrong_request':
        reader.specs['job_train']['request_id'] = 'other'
    elif failure == 'last_not_ready':
        reader.items[0]['details']['durable'] = False
    elif failure == 'wrong_checkpoint':
        reader.specs['job_inference']['spec']['inputs'] = {'checkpoint': {'uri': 'other'}}
    elif failure == 'not_ready':
        reader.jobs['job_inference']['inference']['service_status'] = 'STARTING'
    elif failure == 'empty_response':
        reader.response['choices'][0]['message']['content'] = ''
    else:
        reader.response['model'] = 'other'
    with pytest.raises(ValueError):
        verifier.verify_live(tmp_path, reader.workflow, POLICY, reader)
    if failure not in {'empty_response', 'wrong_model'}:
        assert reader.probes == 0


def test_prepared_does_not_receive_business_reward(tmp_path):
    (tmp_path / 'report.json').write_text(json.dumps({'mode': 'prepared', 'status': 'prepared'}))
    reward, errors, evidence = verifier.evaluate(tmp_path, tmp_path)
    assert reward == 0 and 'Prepared files' in errors[0] and evidence['status'] == 'prepared'


def test_live_requires_trusted_external_workflow(tmp_path, monkeypatch):
    PublicFixture(tmp_path)
    monkeypatch.delenv('RSI_VERIFIER_WORKFLOW_CONFIG', raising=False)
    monkeypatch.delenv('RSI_VERIFIER_WORKFLOW_JSON', raising=False)
    assert verifier.evaluate(tmp_path, tmp_path)[0] == 0
    settings = tmp_path / 'workflow.json'
    settings.write_text('{}')
    monkeypatch.setenv('RSI_VERIFIER_WORKFLOW_CONFIG', str(settings))
    monkeypatch.delenv('RSI_VERIFIER_WORKFLOW_JSON', raising=False)
    reward, errors, _ = verifier.evaluate(tmp_path, tmp_path)
    assert reward == 0 and 'outside candidate' in errors[0]


def test_platform_read_failure_has_no_reward_and_redacts_command_output(tmp_path, monkeypatch):
    output = tmp_path / 'output'
    output.mkdir()
    fixture = PublicFixture(output)
    settings = tmp_path / 'trusted.json'
    settings.write_text(json.dumps(fixture.workflow))
    monkeypatch.setenv('RSI_VERIFIER_WORKFLOW_CONFIG', str(settings))

    def fail_reader(_root):
        raise OSError('synthetic-secret-do-not-print')

    monkeypatch.setattr(verifier, 'PublicReader', fail_reader)
    reward, errors, evidence = verifier.evaluate(output, tmp_path)
    assert reward == 0 and evidence['status'] == 'failed'
    assert 'synthetic-secret-do-not-print' not in str(errors)


@pytest.mark.parametrize('injected_json', [False, True])
def test_live_evaluate_records_platform_loss_evidence(tmp_path, monkeypatch, injected_json):
    output = tmp_path / 'output'
    output.mkdir()
    reader = PublicFixture(output)
    settings = tmp_path / 'trusted.json'
    settings.write_text(json.dumps(reader.workflow))
    if injected_json:
        monkeypatch.setenv('RSI_VERIFIER_WORKFLOW_JSON', json.dumps(reader.workflow))
        monkeypatch.delenv('RSI_VERIFIER_WORKFLOW_CONFIG', raising=False)
    else:
        monkeypatch.setenv('RSI_VERIFIER_WORKFLOW_CONFIG', str(settings))
        monkeypatch.delenv('RSI_VERIFIER_WORKFLOW_JSON', raising=False)
    monkeypatch.delenv('RSI_VERIFIER_LOSS_POLICY', raising=False)
    monkeypatch.setattr(verifier, 'PublicReader', lambda _root: reader)
    reward, errors, evidence = verifier.evaluate(output, tmp_path)
    assert reward == 1 and not errors and evidence['status'] == 'succeeded'
    assert evidence['loss']['distinct_steps'] == 6
    assert evidence['loss']['policy'] == POLICY


def test_public_reader_requires_project_and_inference_authorization(tmp_path, monkeypatch):
    monkeypatch.delenv('RSI_VERIFIER_ALLOW_INFERENCE', raising=False)
    with pytest.raises(ValueError, match='not authorized'):
        verifier.PublicReader(tmp_path)
    monkeypatch.setenv('RSI_VERIFIER_ALLOW_INFERENCE', '1')
    monkeypatch.delenv('ENVLOOP_PROJECT_ID', raising=False)
    with pytest.raises(ValueError, match='identity is incomplete'):
        verifier.PublicReader(tmp_path)


def test_multimodal_probe_uses_fixed_small_image_and_bounded_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv('RSI_VERIFIER_ALLOW_INFERENCE', '1')
    for field in ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID'):
        monkeypatch.setenv('ENVLOOP_' + field, 'synthetic')
    monkeypatch.setattr(verifier.shutil, 'which', lambda _: '/synthetic/el')
    reader = verifier.PublicReader(tmp_path)
    calls = []

    def capture(arguments, **kwargs):
        calls.append((arguments, kwargs))
        return subprocess.CompletedProcess(arguments, 0, stdout='{}')

    monkeypatch.setattr(verifier.subprocess, 'run', capture)
    reader.probe('job_inference', 'example/adapter')
    request = json.loads((tmp_path / 'probe.json').read_text())
    image = request['messages'][0]['content'][0]['image_url']['url']
    assert base64.b64decode(image.split(',', 1)[1]).startswith(b'\x89PNG\r\n\x1a\n')
    assert request['max_tokens'] == 32 and request['model'] == 'example/adapter'
    assert calls[0][0][:4] == ['/synthetic/el', 'job', 'chat', 'job_inference']
    assert calls[0][1]['timeout'] == 55 and calls[0][1]['stdin'] == subprocess.DEVNULL
    assert reader.env['ENVLOOP_HOME'] == str(tmp_path / 'cli-home')
    reader.run('job', 'metrics', 'job_train')
    assert calls[1][0] == ['/synthetic/el', 'job', 'metrics', 'job_train', '--json']


@pytest.mark.parametrize('failure', [None, 'repeated_cursor', 'missing_cursor'])
def test_public_checkpoint_reader_consumes_pages_and_rejects_incomplete_lists(tmp_path, monkeypatch, failure):
    monkeypatch.setenv('RSI_VERIFIER_ALLOW_INFERENCE', '1')
    for field in ('BASE_URL', 'API_KEY', 'WORKSPACE_ID', 'PROJECT_ID'):
        monkeypatch.setenv('ENVLOOP_' + field, 'synthetic')
    monkeypatch.setattr(verifier.shutil, 'which', lambda _: '/synthetic/el')
    reader = verifier.PublicReader(tmp_path)
    pages = [
        {'items': [{'step': 1}], 'next_cursor': 'next'},
        {'items': [{'step': 6}], 'next_cursor': 'next' if failure == 'repeated_cursor' else None,
         'has_more': failure == 'missing_cursor'},
    ]
    calls = []

    def command(arguments):
        calls.append(arguments)
        return pages.pop(0)

    monkeypatch.setattr(reader, 'command', command)
    if failure:
        with pytest.raises(ValueError):
            reader.checkpoints('job_train')
    else:
        assert reader.checkpoints('job_train') == [{'step': 1}, {'step': 6}]
        assert calls[1][-3:] == ['--cursor', 'next', '--json']


@pytest.mark.parametrize('failure', [None, 'wrong_job', 'paginated', 'missing', 'partial', 'multiple'])
def test_frozen_spec_reader_uses_public_endpoint_and_requires_complete_single_job(failure):
    page = {'job_id': 'job_train', 'request_id': 'synthetic', 'next_cursor': None,
            'members': [{'specifications': [{'status': 'complete', 'configuration': {'type': 'train'}}]}]}
    if failure == 'wrong_job':
        page['job_id'] = 'job_other'
    elif failure == 'paginated':
        page['next_cursor'] = 'more'
    elif failure == 'missing':
        page['members'] = []
    elif failure == 'partial':
        page['members'][0]['specifications'][0]['status'] = 'partial'
    elif failure == 'multiple':
        page['members'] *= 2

    def request(method, path):
        assert (method, path) == ('GET', '/v1/jobs/job_train/spec')
        return page

    client = SimpleNamespace(training_jobs=SimpleNamespace(transport=SimpleNamespace(request=request)))
    if failure:
        with pytest.raises(ValueError):
            read_spec.read(client, 'job_train')
    else:
        assert read_spec.read(client, 'job_train')['spec'] == {'type': 'train'}
