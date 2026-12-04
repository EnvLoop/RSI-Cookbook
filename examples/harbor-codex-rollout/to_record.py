"""Convert downloaded ProxyHub evidence to one Record row per real model call."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from envhub.trajectory.evidence import parse


def convert(raw: bytes, job_id: str, trial_id: str) -> list[dict[str, Any]]:
    complete, events = parse(raw)
    if not complete:
        raise ValueError('TRAJECTORY_INCOMPLETE: capture is incomplete; keep the original evidence for diagnosis.')
    calls: dict[str, dict[int, dict[str, Any]]] = {}
    observed: dict[tuple[str, int], set[str]] = {}
    for event in events:
        call_id, attempt, kind = event['request_id'], event['attempt'], event['event']
        seen = observed.setdefault((call_id, attempt), set())
        if 'result' in seen or kind in seen and kind != 'chunk' or kind != 'request' and 'request' not in seen:
            raise ValueError('TRAJECTORY_INVALID: event order is invalid.')
        seen.add(kind)
        item = calls.setdefault(call_id, {}).setdefault(attempt, {
            'attempt': attempt, 'request': None, 'events': [], 'response': None,
            'complete': False, 'usage': None,
        })
        if kind == 'request':
            if not isinstance(event.get('body'), dict):
                raise ValueError('TRAJECTORY_INVALID: missing request body.')
            item['request'] = event['body']
        elif kind == 'chunk':
            if not isinstance(event.get('body'), (str, dict)):
                raise ValueError('TRAJECTORY_INVALID: invalid stream chunk.')
            item['events'].append(event['body'])
        elif kind == 'response':
            item['response'] = event.get('body')
        else:
            if type(event.get('complete')) is not bool or not isinstance(event.get('usage'), (dict, type(None))):
                raise ValueError('TRAJECTORY_INVALID: invalid result.')
            item['complete'], item['usage'] = event['complete'], event.get('usage')
    if not calls:
        raise ValueError('TRAJECTORY_EMPTY')
    result = []
    for call_id, attempts in calls.items():
        if any(not {'request', 'result'} <= observed[(call_id, attempt)] for attempt in attempts):
            raise ValueError('TRAJECTORY_INVALID: an attempt has no request or terminal result.')
        ordered = [attempts[attempt] for attempt in sorted(attempts)]
        result.append({'job_id': job_id, 'trial_id': trial_id, 'call_id': call_id,
                       'attempts': ordered, 'complete': ordered[-1]['complete'], 'capture_complete': complete})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--trial-id', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*', args.name):
        parser.error('--name must be namespace/name.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]*', args.version):
        parser.error('--version must be an explicit version.')
    try:
        raw = args.input.read_bytes()
        rows = convert(raw, args.job_id, args.trial_id)
        content = ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
                          for row in rows).encode('utf-8')
        args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
        (args.output / 'train').mkdir()
        (args.output / 'train/records.jsonl').write_bytes(content)
        (args.output / 'dataset.toml').write_text(
            'schema = "envloop.dataset/v1"\n\n[dataset]\n'
            f'name = {json.dumps(args.name)}\nversion = {json.dumps(args.version)}\ntype = "record"\n\n'
            '[splits.train]\npath = "train/records.jsonl"\n\n[publication]\nprivate = true\n', encoding='utf-8')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    succeeded = sum(row['complete'] for row in rows)
    print(json.dumps({'records': len(rows), 'successful_calls': succeeded, 'failed_calls': len(rows) - succeeded,
                      'capture_complete': True, 'source_sha256': hashlib.sha256(raw).hexdigest(),
                      'records_sha256': hashlib.sha256(content).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
