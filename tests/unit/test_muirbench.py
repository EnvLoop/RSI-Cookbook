"""Offline tests for the MuirBench split/prompt/scoring helpers (synthetic fixtures only)."""

from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

MB = Path(__file__).resolve().parents[2] / 'tasks' / 'train-qwen4-35b-a3b-lora-sft-swift-vllm' / 'solution' / 'muirbench'
sys.path.insert(0, str(MB))
import core


def synth_items(n_pairs: int = 60) -> list[dict]:
    """Counterpart pairs sharing images, plus one giant shared-image component."""
    tasks = ['Counting', 'Ordering', 'Diagram Understanding']
    items = []
    for path_value in range(n_pairs):
        imgs = [f'h{path_value}a', f'h{path_value}b', f'h{path_value}c']
        for field_name in (0, 1):
            idx = str(2 * path_value + field_name)
            items.append({
                'idx': idx, 'task': tasks[path_value % 3], 'question': 'Which is it? <image> vs <image>',
                'options': ['x', '<image>', 'none'], 'answer': 'BC'[field_name], 'counterpart_idx': str(2 * path_value + 1 - field_name),
                'image_sha256': imgs if field_name == 0 else imgs[::-1],
            })
    for pair_index in range(15):
        items.append({'idx': f'big{pair_index}', 'task': 'Counting', 'question': 'q', 'options': ['a', 'b'],
                      'answer': 'A', 'counterpart_idx': '', 'image_sha256': ['shared', f'u{pair_index}']})
    return items


def test_groups_pair_counterparts_and_shared_images():
    items = synth_items()
    group_map = core.build_groups(items)
    assert group_map['0'] == group_map['1'] and group_map['0'] != group_map['2']
    assert len({group_map[f'big{pair_index}'] for pair_index in range(15)}) == 1


def test_split_is_disjoint_deterministic_and_excludes_giant_group():
    items = synth_items()
    group_map = core.build_groups(items)
    sizes = {'train': 60, 'dev': 20, 'test': 30}
    arguments = core.select_splits(items, group_map, sizes, 'seed')
    second_value = core.select_splits(items, group_map, sizes, 'seed')
    assert arguments == second_value
    assert core.select_splits(items, group_map, sizes, 'other') != arguments
    leak = core.assert_no_leakage(items, group_map, arguments)
    assert leak['groups'] > 0
    assert not any(item_index.startswith('big') for split_value in arguments.values() for item_index in split_value)
    for split_value, item_count in sizes.items():
        assert 0 < len(arguments[split_value]) <= item_count


def test_leakage_check_catches_shared_image_across_splits():
    items = synth_items(4)
    group_map = core.build_groups(items)
    sel = {'train': ['0', '1'], 'dev': ['2', '3'], 'test': ['4', '5']}
    core.assert_no_leakage(items, group_map, sel)
    items[2]['image_sha256'] = items[0]['image_sha256']
    with pytest.raises(AssertionError):
        core.assert_no_leakage(items, group_map, sel)


def test_interleave_places_images_in_order_and_never_drops():
    item = {'question': 'Compare <image> and <image>.', 'options': ['<image>', 'no'],
            'image_sha256': ['a', 'b', 'c']}
    blocks = core.interleave(item, lambda item_index: {'type': 'image', 'i': item_index})
    assert [second_value['i'] for second_value in blocks if second_value['type'] == 'image'] == [0, 1, 2]

    item2 = {'question': 'q', 'options': ['x', 'y'], 'image_sha256': ['a', 'b']}
    blocks2 = core.interleave(item2, lambda item_index: {'type': 'image', 'i': item_index})
    assert blocks2[0] == {'type': 'image', 'i': 0} and blocks2[1] == {'type': 'image', 'i': 1}

    item3 = {'question': '<image> <image>', 'options': ['x'], 'image_sha256': ['a']}
    texts = ''.join(second_value['text'] for second_value in core.interleave(item3, lambda item_index: {'type': 'image'}) if second_value['type'] == 'text')
    assert '<image>' in texts


def test_sft_and_eval_requests_share_prompt_structure():
    item = {'question': 'Pick <image>', 'options': ['<image>', 'none'], 'image_sha256': ['a', 'b'], 'answer': 'B'}
    rec = core.sft_record(item, ['QQ==', 'Qg=='])
    assert rec['completion'][0]['content'][0]['text'] == 'B' and len(rec['images']) == 2
    req = core.eval_request(item, ['data:image/jpeg;base64,QQ==', 'data:image/jpeg;base64,Qg=='])
    assert req['temperature'] == 0 and req['chat_template_kwargs'] == {'enable_thinking': False}
    kinds = [second_value['type'] for second_value in req['messages'][0]['content']]
    assert kinds.count('image_url') == 2
    assert [second_value['type'] for second_value in rec['prompt'][0]['content']].count('image') == 2


@pytest.mark.parametrize('text,item_count,want', [
    ('C', 5, 'C'), ('(B)', 4, 'B'), ('Answer: D.', 5, 'D'), ('E', 4, None),
    ('a cat', 5, None), ('', 4, None), (None, 4, None), ('The answer is B because', 4, 'B'),
])
def test_extract_choice(text, item_count, want):
    assert core.extract_choice(text, item_count) == want


def test_lift_never_claims_relative_gain_at_zero_baseline():
    zero_lift = core.lift(0.0, 0.2)
    assert zero_lift['relative'] is None and zero_lift['relative_defined'] is False and zero_lift['absolute_pp'] == pytest.approx(20.0)
    record = core.lift(0.4, 0.46)
    assert record['relative'] == pytest.approx(0.15) and record['absolute_pp'] == pytest.approx(6.0)


def test_paired_bootstrap_detects_clear_gain_and_handles_zero_baseline():
    ids = [str(item_index) for item_index in range(60)]
    groups = {item_index: f'g{int(item_index) // 2}' for item_index in ids}
    base = {item_index: int(int(item_index) % 3 == 0) for item_index in ids}
    cand = {item_index: 1 for item_index in ids}
    bs = core.paired_bootstrap(base, cand, groups, iters=500, seed=1)
    assert bs['diff_ci95'][0] > 0 and bs['p_diff_le_0'] == 0
    zero = core.paired_bootstrap({item_index: 0 for item_index in ids}, cand, groups, iters=100, seed=1)
    assert zero['relative_ci95'] is None


def test_score_cli_end_to_end(tmp_path):
    labels = [{'id': str(item_index), 'answer': 'AB'[item_index % 2], 'task': 'T', 'group': f'g{item_index // 2}', 'n_options': 2} for item_index in range(8)]
    core.write_jsonl(str(tmp_path / 'labels.jsonl'), labels)
    core.write_jsonl(str(tmp_path / 'base.jsonl'), [{'id': label_value['id'], 'text': 'A'} for label_value in labels])
    core.write_jsonl(str(tmp_path / 'cand.jsonl'), [{'id': label_value['id'], 'text': label_value['answer']} for label_value in labels])
    out = subprocess.run([sys.executable, '-I', str(MB / 'score.py'), '--labels', str(tmp_path / 'labels.jsonl'),
                          '--baseline', str(tmp_path / 'base.jsonl'), '--candidate', str(tmp_path / 'cand.jsonl'),
                          '--bootstrap-iters', '200'], capture_output=True, text=True, check=True)
    res = json.loads(out.stdout)
    assert res['baseline']['accuracy'] == 0.5 and res['candidate']['accuracy'] == 1.0
    assert res['lift']['absolute_pp'] == pytest.approx(50.0) and res['lift']['relative'] == pytest.approx(1.0)

    core.write_jsonl(str(tmp_path / 'bad.jsonl'), [{'id': 'zzz', 'text': 'A'}])
    bad = subprocess.run([sys.executable, '-I', str(MB / 'score.py'), '--labels', str(tmp_path / 'labels.jsonl'),
                          '--predictions', str(tmp_path / 'bad.jsonl')], capture_output=True, text=True)
    assert bad.returncode != 0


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


def test_run_eval_with_fake_el_is_resumable_and_records_errors(tmp_path):
    el = tmp_path / 'el'
    el.write_text(FAKE_EL)
    el.chmod(0o755)
    reqs = [{'id': str(item_index), 'request': {'temperature': 0, 'messages': [
        {'role': 'user', 'content': [{'type': 'text', 'text': 'FAIL' if item_index == 2 else 'q'}]}]}} for item_index in range(4)]
    core.write_jsonl(str(tmp_path / 'req.jsonl'), reqs)
    out = tmp_path / 'p.jsonl'
    cmd = [sys.executable, '-I', str(MB / 'run_eval.py'), '--job-id', 'job_x', '--requests', str(tmp_path / 'req.jsonl'),
           '--out', str(out), '--el', str(el), '--concurrency', '2', '--timeout-seconds', '5']
    record = subprocess.run(cmd, capture_output=True, text=True)
    assert record.returncode != 0 and 'inference requests failed' in record.stderr
    rows = {element['id']: element for element in core.read_jsonl(str(out))}
    assert len(rows) == 4 and 'error' in rows['2'] and rows['0']['text'] == 'B' and rows['0']['model'] == 'base-m'
    meta = json.loads(Path(str(out) + '.meta.json').read_text())
    assert meta['errors'] == 1 and meta['served_models'] == ['base-m'] and len(meta['requests_sha256']) == 64

    repeated = subprocess.run(cmd, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert len(core.read_jsonl(str(out))) == 4

    out2 = tmp_path / 'a.jsonl'
    adapter_result = subprocess.run(cmd[:-8] + ['--out', str(out2), '--el', str(el), '--model', 'my-adapter'], capture_output=True, text=True)
    assert adapter_result.returncode != 0
    assert {element.get('model') for element in core.read_jsonl(str(out2)) if 'model' in element} == {'my-adapter'}


def test_estimate_tokens_follows_qwen4_processor_rule():
    assert core.smart_resize(640, 480) == (640, 480)
    assert core.smart_resize(100, 100) == (256, 256)
    assert core.image_token_count(640, 480) == (640 // 16) * (480 // 16) // 4 + 2
    est = core.estimate_tokens({'question': 'q', 'options': ['a', 'b']}, [(640, 480)] * 2, count_text=lambda text_value: 5)
    assert est['image_tokens'] == 2 * (300 + 2) and est['text_tokens'] == 17


@pytest.mark.parametrize('change', ['job', 'model', 'requests'])
def test_run_eval_refuses_predictions_from_different_execution(tmp_path, change):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL)
    executable.chmod(0o755)
    requests_path = tmp_path / 'requests.jsonl'
    core.write_jsonl(str(requests_path), [{'id': 'one', 'request': {
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'question'}]}]}}])
    output = tmp_path / 'predictions.jsonl'
    command = [sys.executable, '-I', str(MB / 'run_eval.py'), '--job-id', 'job_one',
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


def test_run_eval_rejects_wrong_model_and_retries_only_explicitly(tmp_path):
    executable = tmp_path / 'el'
    executable.write_text(FAKE_EL.replace('"model": body["model"]', '"model": "wrong-model"'))
    executable.chmod(0o755)
    requests_path = tmp_path / 'requests.jsonl'
    core.write_jsonl(str(requests_path), [{'id': 'one', 'request': {
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'question'}]}]}}])
    output = tmp_path / 'predictions.jsonl'
    command = [sys.executable, '-I', str(MB / 'run_eval.py'), '--job-id', 'job_one',
               '--requests', str(requests_path), '--out', str(output), '--el', str(executable)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'expected model' in core.read_jsonl(str(output))[0]['error']
    executable.write_text(FAKE_EL)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    subprocess.run(command + ['--retry-errors'], check=True, capture_output=True, text=True)
    predictions = core.read_jsonl(str(output))
    assert len(predictions) == 1 and predictions[0]['model'] == 'base-m' and 'error' not in predictions[0]


def test_prepare_keeps_training_development_and_test_separate(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('muirbench_prepare', MB / 'prepare.py')
    assert spec is not None and spec.loader is not None
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    items = synth_items(10)[:20]
    raw = {item['idx']: [b'synthetic'] * len(item['image_sha256']) for item in items}
    shard = tmp_path / 'synthetic.parquet'
    shard.write_bytes(b'synthetic fixture')
    monkeypatch.setattr(prepare, 'load_items', lambda paths: (items, raw))
    monkeypatch.setattr(prepare, 'reencode', lambda blob: (blob, (256, 256)))
    output = tmp_path / 'prepared'
    monkeypatch.setattr(sys, 'argv', ['prepare.py', '--output', str(output), '--shards', str(shard),
                                    '--train', '8', '--dev', '4', '--test', '4'])
    prepare.main()
    training = json.loads((output / 'dataset.json').read_text())
    development = json.loads((output / 'dev-eval.json').read_text())
    assert set(training['splits']) == {'train'}
    assert set(development['splits']) == {'dev'}
    assert {path.name for path in (output / 'dataset').iterdir()} == {'train.jsonl'}
    assert {path.name for path in (output / 'dev-eval').iterdir()} == {'dev.jsonl'}
    assert len(core.read_jsonl(str(output / 'dataset/train.jsonl'))) == 8
    assert len(core.read_jsonl(str(output / 'dev-eval/dev.jsonl'))) == 4
    assert len(core.read_jsonl(str(output / 'private/test.labels.jsonl'))) == 4
