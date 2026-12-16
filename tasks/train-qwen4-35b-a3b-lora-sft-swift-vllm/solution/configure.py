"""Render Qwen4 training and inference requests from an external workflow configuration."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from typing import Any


def object_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value


def text_value(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string')
    return value


def render_requests(config: dict[str, Any], environment: Path, checkpoint: str | None = None) -> dict[str, Any]:
    unknown = config.keys() - {'run_id', 'runner', 'train', 'inference'}
    if unknown:
        raise ValueError(f'unknown workflow settings: {sorted(unknown)}')
    run_id = text_value(config.get('run_id'), 'run_id')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}', run_id):
        raise ValueError('run_id must contain 1-64 letters, digits, dots, underscores or hyphens')
    runner = text_value(config.get('runner'), 'runner')
    requests: dict[str, Any] = {}
    for kind in ('train', 'inference'):
        settings = object_value(config.get(kind), kind)
        allowed = {'recipe', 'resources', 'params', 'budget'}
        allowed |= {'inputs', 'outputs'} if kind == 'train' else {'scaling'}
        if settings.keys() - allowed:
            raise ValueError(f'unknown {kind} settings: {sorted(settings.keys() - allowed)}')
        request = json.loads((environment / f'{kind}.job.json').read_text(encoding='utf-8'))
        spec = request['spec']
        spec['runner'] = runner
        spec['recipe'] = text_value(settings.get('recipe'), f'{kind}.recipe')
        spec['name'] = f'qwen4-{run_id}-{kind}'
        for field, value in settings.items():
            if field == 'recipe':
                continue
            if field == 'budget' and value is None:
                spec.pop('budget', None)
                continue
            supplied = object_value(value, f'{kind}.{field}')
            spec[field] = deepcopy(supplied) if field == 'inputs' else {**spec.get(field, {}), **supplied}
        if 'budget' in spec:
            budget = spec['budget'].get('max_cost_usd')
            if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
                raise ValueError(f'{kind}.budget.max_cost_usd must be finite and positive')
        request['request_id'] = f'qwen4-{run_id}-{kind}'
        requests[f'{kind}-request.json'] = request

    training = requests['train-request.json']['spec']
    inputs = object_value(config['train'].get('inputs'), 'train.inputs')
    if 'train_dataset' not in inputs or inputs.keys() - {'train_dataset', 'eval_dataset'}:
        raise ValueError('train.inputs requires train_dataset and optionally eval_dataset')
    for name, value in inputs.items():
        dataset = object_value(value, f'train.inputs.{name}')
        for field in ('uri', 'config', 'split'):
            text_value(dataset.get(field), f'train.inputs.{name}.{field}')
        digest = text_value(dataset.get('manifest_sha256'), f'train.inputs.{name}.manifest_sha256')
        if not re.fullmatch(r'[a-f0-9]{64}', digest):
            raise ValueError(f'train.inputs.{name}.manifest_sha256 must be a SHA-256 digest')
    text_value(config['train'].get('outputs', {}).get('model'), 'train.outputs.model')
    training['outputs']['revision'] = run_id
    if checkpoint is not None:
        adapter = deepcopy(requests['inference-request.json'])
        adapter['request_id'] = f'qwen4-{run_id}-adapter'
        adapter['spec']['name'] = f'qwen4-{run_id}-adapter'
        adapter['spec']['inputs'] = {'checkpoint': {'uri': text_value(checkpoint, 'checkpoint')}}
        adapter['spec']['params'].setdefault('max_lora_rank', 16)
        requests['adapter-request.json'] = adapter
    return requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='external workflow JSON file')
    parser.add_argument('--output', type=Path, help='new request output directory')
    parser.add_argument('--checkpoint', help='actual Checkpoint URI returned by training, for adapter inference')
    parser.add_argument('--environment', type=Path, default=Path(__file__).resolve().parents[1] / 'environment')
    parser.add_argument('--plan', action='store_true', help='show configuration and output contracts without platform access')
    arguments = parser.parse_args()
    if arguments.plan:
        print(json.dumps({'config': str(arguments.environment / 'workflow.example.json'),
                          'outputs': ['train-request.json', 'inference-request.json'],
                          'with_checkpoint': 'adapter-request.json', 'platform_writes': False}, indent=2))
        return
    if arguments.config is None or arguments.output is None:
        parser.error('--config and --output are required unless --plan is set')
    try:
        config = object_value(json.loads(arguments.config.read_text(encoding='utf-8')), 'workflow')
        requests = render_requests(config, arguments.environment, arguments.checkpoint)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    arguments.output.mkdir(parents=True, exist_ok=False)
    for name, request in requests.items():
        (arguments.output / name).write_text(json.dumps(request, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(arguments.output)


if __name__ == '__main__':
    main()
