"""Prepare secret-free Profile and Job files without contacting a platform."""
from __future__ import annotations

import argparse
import json
import math
import re
import tomllib
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

FIELDS = {
    'runner', 'profile_name', 'profile_version', 'agent_version',
    'agent_reasoning_effort', 'agent_setup_timeout_seconds', 'model_name',
    'model_base_url', 'dataset_uri', 'dataset_split', 'timeout_seconds',
    'cpus', 'memory_mb', 'storage_mb', 'max_cost_usd',
}
EFFORTS = {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
NAME = r'[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*'
VERSION = r'[A-Za-z0-9][A-Za-z0-9._+-]*'


def checked(settings: dict[str, Any]) -> dict[str, Any]:
    if set(settings) != FIELDS:
        raise ValueError('Settings must contain exactly the fields in settings.example.toml; no credentials.')
    for key in FIELDS - {'max_cost_usd', 'agent_setup_timeout_seconds', 'timeout_seconds',
                         'cpus', 'memory_mb', 'storage_mb'}:
        value = settings[key]
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(f'{key} must be a non-empty string without surrounding whitespace.')
    if not re.fullmatch(r'envloop/harbor@[0-9a-f]{40}', settings['runner']):
        raise ValueError('runner must pin a published envloop/harbor revision with its full 40-hex commit.')
    if not re.fullmatch(NAME, settings['profile_name']) or '..' in settings['profile_name']:
        raise ValueError('profile_name must be namespace/name.')
    if not re.fullmatch(VERSION, settings['profile_version']) or settings['profile_version'] == 'latest':
        raise ValueError('profile_version must be an explicit version.')
    if not re.fullmatch(r'\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?', settings['agent_version']):
        raise ValueError('agent_version must be an exact Codex version, not latest or a range.')
    if settings['agent_reasoning_effort'] not in EFFORTS:
        raise ValueError('agent_reasoning_effort is not supported by this Runner contract.')
    if '/' in settings['model_name'] or any(char.isspace() for char in settings['model_name']):
        raise ValueError('model_name must be a model ID without slashes or whitespace.')
    endpoint = urlsplit(settings['model_base_url'])
    if (endpoint.scheme != 'https' or not endpoint.hostname or endpoint.username is not None
            or endpoint.password is not None or endpoint.query or endpoint.fragment):
        raise ValueError('model_base_url must be an HTTPS API base URL without credentials, query or fragment.')
    if not re.fullmatch(r'envloop://datasets/' + NAME + '@' + VERSION, settings['dataset_uri']):
        raise ValueError('dataset_uri must be a fixed envloop://datasets/namespace/name@version URI.')
    if settings['dataset_uri'].endswith('@latest'):
        raise ValueError('dataset_uri must pin an explicit Dataset version.')
    for key in ('agent_setup_timeout_seconds', 'timeout_seconds', 'cpus', 'memory_mb', 'storage_mb'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if not 60 <= settings['agent_setup_timeout_seconds'] <= 1800:
        raise ValueError('agent_setup_timeout_seconds must be in 60..1800.')
    cost = settings['max_cost_usd']
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0:
        raise ValueError('max_cost_usd must be finite and positive.')
    return settings


def documents(settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    checked(settings)
    profile = {
        'schema': 'envloop.profile/v5',
        'name': settings['profile_name'],
        'type': 'bench',
        'runner': settings['runner'],
        'params': {
            'agent_name': 'codex',
            'agent_version': settings['agent_version'],
            'agent_reasoning_effort': settings['agent_reasoning_effort'],
            'agent_setup_timeout_seconds': settings['agent_setup_timeout_seconds'],
            'harbor_env': 'docker',
            'model_name': settings['model_name'],
            'model_protocol': 'openai-responses',
            'model_base_url': settings['model_base_url'],
            'proxyhub': True,
            'publish_dataset': True,
        },
        'secret_params': ['model_api_key'],
    }
    request = {
        'request_id': 'harbor-codex-' + uuid.uuid4().hex,
        'spec': {
            'schema': 'envloop.job/v2',
            'type': 'bench',
            'profile': settings['profile_name'] + '@' + settings['profile_version'],
            'inputs': {'dataset': {'uri': settings['dataset_uri'], 'split': settings['dataset_split']}},
            'params': {'timeout_seconds': settings['timeout_seconds']},
            'resources': {key: settings[key] for key in ('cpus', 'memory_mb', 'storage_mb')},
            'budget': {'max_cost_usd': settings['max_cost_usd']},
        },
    }
    return profile, request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='Print the workflow without reading credentials or calling APIs')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.plan:
        print('Verify access and published Runner -> upload/get Harbor Dataset -> prepare and publish Profile')
        print('-> submit Bench Job -> inspect Job/Trial -> download/verify Artifacts and automatic trajectory')
        print('-> optionally convert captured calls to Record -> verify Dataset and resource cleanup.')
        return
    if args.config is None or args.output is None:
        parser.error('Use --plan, or provide both --config and a new --output directory.')
    try:
        with args.config.open('rb') as stream:
            profile, request = documents(tomllib.load(stream))
        args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
        for name, value in (('profile.json', profile), ('request.json', request)):
            path = args.output / name
            path.touch(mode=0o600, exist_ok=False)
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f'Prepared {args.output / "profile.json"} and {args.output / "request.json"}; no API calls made.')


if __name__ == '__main__':
    main()
