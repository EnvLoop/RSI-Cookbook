"""Offline workflow checks with synthetic assets and a public CLI test double."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

TASK = Path(__file__).resolve().parents[2] / 'tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm'


def load_helper(name):
    spec = importlib.util.spec_from_file_location('qwen4_' + name, TASK / 'solution' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


configure = load_helper('configure')
evaluate = load_helper('evaluate')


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


def test_external_datasets_parameters_and_resources_are_rendered(workflow):
    development = {**workflow['train']['inputs']['train_dataset'], 'split': 'custom_dev'}
    workflow['train']['inputs']['eval_dataset'] = development
    workflow['train']['params'] = {'max_steps': 12, 'max_length': 8192}
    workflow['train']['resources'] = {'cpus': 40}
    workflow['inference']['params']['max_model_len'] = 8192
    requests = configure.render_requests(workflow, TASK / 'environment')
    train = requests['train-request.json']['spec']
    inference = requests['inference-request.json']['spec']
    assert train['inputs'] == workflow['train']['inputs']
    assert train['params']['max_steps'] == 12 and train['params']['max_length'] == 8192
    assert train['params']['max_retries'] == 0
    assert train['resources']['cpus'] == 40 and train['resources']['gpus'] == 2
    assert train['outputs'] == {'model': 'example/adapter', 'revision': 'synthetic-run-1'}
    assert train['runner'] == inference['runner'] == workflow['runner']
    assert inference['params']['max_model_len'] == 8192
    assert 'inputs' not in inference
    second = deepcopy(workflow)
    second['train']['inputs']['train_dataset']['uri'] = 'envloop://datasets/example/other@v2'
    assert configure.render_requests(second, TASK / 'environment')['train-request.json']['spec']['inputs'] != train['inputs']


def test_adapter_uses_actual_checkpoint_and_a_separate_request(workflow):
    checkpoint = 'envloop://checkpoints/example/adapter@v1'
    workflow['inference']['params']['max_lora_rank'] = 32
    requests = configure.render_requests(workflow, TASK / 'environment', checkpoint)
    adapter = requests['adapter-request.json']
    baseline = requests['inference-request.json']
    assert adapter['spec']['inputs'] == {'checkpoint': {'uri': checkpoint}}
    assert adapter['spec']['params']['max_lora_rank'] == 32
    assert adapter['request_id'] != baseline['request_id']
    assert 'inputs' not in baseline['spec']


def test_explicit_null_removes_inherited_job_budgets(workflow):
    workflow['train']['budget'] = None
    workflow['inference']['budget'] = None
    requests = configure.render_requests(workflow, TASK / 'environment',
                                         'envloop://checkpoints/example/adapter@v1')
    assert len(requests) == 3
    assert all('budget' not in request['spec'] and 'budget' not in request for request in requests.values())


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


def test_configure_cli_does_not_overwrite_existing_requests(workflow, tmp_path):
    settings = tmp_path / 'workflow.json'
    settings.write_text(json.dumps(workflow))
    output = tmp_path / 'requests'
    command = [sys.executable, '-I', str(TASK / 'solution/configure.py'),
               '--config', str(settings), '--output', str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    original = (output / 'train-request.json').read_bytes()
    workflow['train']['params']['max_steps'] = 99
    settings.write_text(json.dumps(workflow))
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert (output / 'train-request.json').read_bytes() == original


FAKE_EL = '''#!/usr/bin/env python3
import json, sys
a = sys.argv[1:]
if a[:2] == ["job", "get"]:
    print(json.dumps({"inference": {"service_status": "READY", "model": "base-m"}}))
elif a[:2] == ["job", "chat"]:
    body = json.load(open(a[a.index("--spec") + 1]))
    first = body["messages"][0]["content"][0]["text"]
    if "FAIL" in first:
        sys.stderr.write("boom"); sys.exit(2)
    print(json.dumps({"model": body["model"], "usage": {"total_tokens": 3},
                      "choices": [{"message": {"content": "B"}}]}))
else:
    sys.exit(9)
'''

BLOCKING_STDIN_EL = '''#!/usr/bin/env python3
import json, sys
sys.stdin.read()
if sys.argv[1:3] == ["job", "get"]:
    print(json.dumps({"inference": {"service_status": "READY", "model": "base-m"}}))
else:
    print(json.dumps({"model": "base-m", "usage": {}, "choices": [{"message": {"content": "A"}}]}))
'''


def test_evaluate_with_fake_el_is_resumable_and_records_errors(tmp_path):
    el = tmp_path / 'el'
    el.write_text(FAKE_EL)
    el.chmod(0o755)
    reqs = [{'id': str(item_index), 'request': {'temperature': 0, 'messages': [
        {'role': 'user', 'content': [{'type': 'text', 'text': 'FAIL' if item_index == 2 else 'q'}]}]}} for item_index in range(4)]
    evaluate.write_jsonl(str(tmp_path / 'req.jsonl'), reqs)
    out = tmp_path / 'p.jsonl'
    cmd = [sys.executable, '-I', str(TASK / 'solution/evaluate.py'), '--job-id', 'job_x', '--requests', str(tmp_path / 'req.jsonl'),
           '--out', str(out), '--el', str(el), '--concurrency', '2', '--timeout-seconds', '5']
    record = subprocess.run(cmd, capture_output=True, text=True)
    assert record.returncode != 0 and 'inference requests failed' in record.stderr
    rows = {element['id']: element for element in evaluate.read_jsonl(str(out))}
    assert len(rows) == 4 and 'error' in rows['2'] and rows['0']['text'] == 'B' and rows['0']['model'] == 'base-m'
    meta = json.loads(Path(str(out) + '.meta.json').read_text())
    assert meta['errors'] == 1 and meta['served_models'] == ['base-m'] and len(meta['requests_sha256']) == 64

    repeated = subprocess.run(cmd, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert len(evaluate.read_jsonl(str(out))) == 4

    out2 = tmp_path / 'a.jsonl'
    adapter_result = subprocess.run(cmd[:-8] + ['--out', str(out2), '--el', str(el), '--model', 'my-adapter'], capture_output=True, text=True)
    assert adapter_result.returncode != 0
    assert {element.get('model') for element in evaluate.read_jsonl(str(out2)) if 'model' in element} == {'my-adapter'}


def test_evaluate_does_not_inherit_open_stdin(tmp_path):
    el = tmp_path / 'el'
    el.write_text(BLOCKING_STDIN_EL)
    el.chmod(0o755)
    requests = tmp_path / 'requests.jsonl'
    evaluate.write_jsonl(str(requests), [{'id': 'one', 'request': {'messages': [{'role': 'user', 'content': 'q'}]}}])
    output = tmp_path / 'predictions.jsonl'
    command = [sys.executable, '-I', str(TASK / 'solution/evaluate.py'), '--job-id', 'job_one',
               '--requests', str(requests), '--out', str(output), '--el', str(el), '--timeout-seconds', '2']
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        process.wait(timeout=5)
        stdout, stderr = process.communicate(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 0, stderr.decode()
    assert evaluate.read_jsonl(str(output))[0]['text'] == 'A'


@pytest.mark.parametrize('change', ['job', 'model', 'requests'])
def test_evaluate_refuses_predictions_from_different_execution(tmp_path, change):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL)
    executable.chmod(0o755)
    requests_path = tmp_path / 'requests.jsonl'
    evaluate.write_jsonl(str(requests_path), [{'id': 'one', 'request': {
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'question'}]}]}}])
    output = tmp_path / 'predictions.jsonl'
    command = [sys.executable, '-I', str(TASK / 'solution/evaluate.py'), '--job-id', 'job_one',
               '--requests', str(requests_path), '--out', str(output), '--el', str(executable)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    original_predictions = output.read_bytes()
    if change == 'job':
        command[command.index('job_one')] = 'job_two'
    elif change == 'model':
        command.extend(['--model', 'different-adapter'])
    else:
        requests_path.write_text(requests_path.read_text().replace('question', 'changed'))
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and 'another Job, model or request set' in result.stderr
    assert output.read_bytes() == original_predictions


def test_evaluate_rejects_wrong_model_and_retries_only_explicitly(tmp_path):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL.replace('"model": body["model"]', '"model": "wrong-model"'))
    executable.chmod(0o755)
    requests_path = tmp_path / 'requests.jsonl'
    evaluate.write_jsonl(str(requests_path), [{'id': 'one', 'request': {
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'question'}]}]}}])
    output = tmp_path / 'predictions.jsonl'
    command = [sys.executable, '-I', str(TASK / 'solution/evaluate.py'), '--job-id', 'job_one',
               '--requests', str(requests_path), '--out', str(output), '--el', str(executable)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'expected model' in evaluate.read_jsonl(str(output))[0]['error']
    executable.write_text(FAKE_EL)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    subprocess.run(command + ['--retry-errors'], check=True, capture_output=True, text=True)
    predictions = evaluate.read_jsonl(str(output))
    assert len(predictions) == 1 and predictions[0]['model'] == 'base-m' and 'error' not in predictions[0]


def test_evaluate_preserves_external_multimodal_requests_and_free_text(tmp_path):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL.replace('"content": "B"', '"content": json.dumps(body)'))
    executable.chmod(0o755)
    request = {
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Describe these images in a paragraph.'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,Qg=='}},
        ]}],
        'temperature': 0.3, 'top_p': 0.9, 'max_tokens': 128,
    }
    requests_path = tmp_path / 'requests.jsonl'
    evaluate.write_jsonl(str(requests_path), [{'id': 'external-image-pair', 'request': request}])
    output = tmp_path / 'predictions.jsonl'
    subprocess.run([sys.executable, '-I', str(TASK / 'solution/evaluate.py'),
                    '--job-id', 'job_one', '--requests', str(requests_path),
                    '--out', str(output), '--el', str(executable)], check=True, capture_output=True, text=True)
    prediction = evaluate.read_jsonl(str(output))[0]
    assert json.loads(prediction['text']) == {**request, 'model': 'base-m'}


def test_evaluate_records_empty_responses_as_failures(tmp_path):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL.replace('"content": "B"', '"content": ""'))
    executable.chmod(0o755)
    requests_path = tmp_path / 'requests.jsonl'
    evaluate.write_jsonl(str(requests_path), [{'id': 'one', 'request': {
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'question'}]}]}}])
    output = tmp_path / 'predictions.jsonl'
    result = subprocess.run([sys.executable, '-I', str(TASK / 'solution/evaluate.py'),
                             '--job-id', 'job_one', '--requests', str(requests_path),
                             '--out', str(output), '--el', str(executable)], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'empty or non-text content' in evaluate.read_jsonl(str(output))[0]['error']
