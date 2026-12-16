"""Collect predictions for externally supplied chat requests; scoring belongs to the caller.

Each JSONL row has a unique id and a request object accepted by el job chat.
Predictions can contain arbitrary text; this helper never reads labels or chooses a metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def el_json(el: str, args: list[str], timeout: int) -> dict[str, Any]:
    process_result = subprocess.run([el, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if process_result.returncode != 0:
        raise RuntimeError((process_result.stderr or process_result.stdout).strip()[-800:])
    return json.loads(process_result.stdout)


def sha256_file(path: str) -> str:
    hash_state = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hash_state.update(chunk)
    return hash_state.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job-id')
    ap.add_argument('--requests')
    ap.add_argument('--out')
    ap.add_argument('--model', help='served model/adapter alias (default: the Job base model)')
    ap.add_argument('--el', default='el')
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--timeout-seconds', type=int, default=180)
    ap.add_argument('--limit', type=int, help='only the first N requests (smoke tests)')
    ap.add_argument('--retry-errors', action='store_true', help='retry recorded failures on the same Job and request set')
    ap.add_argument('--plan', action='store_true', help='show the external request contract without platform access')
    arguments = ap.parse_args()
    if arguments.plan:
        print(json.dumps({'requests': {'id': 'unique-sample-id', 'request': {'messages': []}},
                          'outputs': ['id', 'text', 'model', 'usage'],
                          'scoring': 'external', 'platform_writes': False}, indent=2))
        return
    if not arguments.job_id or not arguments.requests or not arguments.out:
        ap.error('--job-id, --requests and --out are required unless --plan is set')
    if arguments.concurrency < 1 or arguments.timeout_seconds < 1 or (arguments.limit is not None and arguments.limit < 1):
        ap.error('concurrency, timeout and limit must be positive')

    job = el_json(arguments.el, ['job', 'get', arguments.job_id, '--json'], 60)
    inf = job.get('inference') or {}
    if inf.get('service_status') != 'READY':
        raise SystemExit(f'inference service is not READY: {inf.get("service_status")!r}')
    model = arguments.model or inf.get('model')
    if not model:
        raise SystemExit('no model name available; pass --model')

    rows = read_jsonl(arguments.requests)
    if arguments.limit:
        rows = rows[:arguments.limit]
    expected_ids = {str(record['id']) for record in rows}
    if not rows or len(expected_ids) != len(rows):
        raise SystemExit('requests must have unique ids and contain at least one row')
    if any(not isinstance(record.get('request'), dict) or not record['request'].get('messages') for record in rows):
        raise SystemExit('each request must contain chat messages')
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(str(out) + '.meta.json')
    identity = {'job_id': arguments.job_id, 'requests_sha256': sha256_file(arguments.requests),
                'requested_model': model, 'expected': len(rows)}
    previous = read_jsonl(str(out)) if out.exists() else []
    if previous:
        if not metadata_path.exists():
            raise SystemExit('existing predictions have no provenance metadata')
        previous_meta = json.loads(metadata_path.read_text())
        if any(previous_meta.get(key) != value for key, value in identity.items()):
            raise SystemExit('existing predictions belong to another Job, model or request set')
        previous_ids = [str(record['id']) for record in previous]
        if len(set(previous_ids)) != len(previous_ids) or not set(previous_ids) <= expected_ids:
            raise SystemExit('existing predictions have duplicate or unknown ids')
        if any(not record.get('error') and record.get('model') != model for record in previous):
            raise SystemExit('existing predictions contain another served model')
    metadata_path.write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
    if arguments.retry_errors:
        previous = [record for record in previous if not record.get('error')]
        write_jsonl(str(out), previous)
    done = {str(record['id']) for record in previous}
    todo = [record for record in rows if str(record['id']) not in done]
    lock = threading.Lock()

    def one(row: dict[str, Any]) -> dict[str, Any]:
        body = {**row['request'], 'model': model}
        with tempfile.NamedTemporaryFile('w', prefix='.chat-', suffix='.json', dir=out.parent, delete=False) as stream:
            json.dump(body, stream)
            spec = stream.name
        try:
            resp = el_json(arguments.el, ['job', 'chat', arguments.job_id, '--spec', spec,
                                  '--timeout-seconds', str(arguments.timeout_seconds), '--json'], arguments.timeout_seconds + 30)
            if resp.get('model') != model:
                raise ValueError(f'expected model {model!r}, received {resp.get("model")!r}')
            msg = resp['choices'][0]['message']['content']
            if isinstance(msg, list):
                msg = ''.join(process_result.get('text', '') for process_result in msg if isinstance(process_result, dict))
            if not isinstance(msg, str) or not msg.strip():
                raise ValueError('inference returned empty or non-text content')
            return {'id': row['id'], 'text': msg, 'model': resp.get('model'), 'usage': resp.get('usage')}
        except Exception as error:
            return {'id': row['id'], 'error': str(error)[:400]}
        finally:
            Path(spec).unlink(missing_ok=True)

    def worker(row: dict[str, Any]) -> None:
        res = one(row)
        with lock, open(out, 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(res, ensure_ascii=False) + '\n')

    with ThreadPoolExecutor(max_workers=arguments.concurrency) as pool:
        list(pool.map(worker, todo))

    final = read_jsonl(str(out))
    errors = sum(1 for record in final if record.get('error'))
    models = sorted({str(record.get('model')) for record in final if record.get('model')})
    meta = identity | {'served_models': models, 'rows': len(final), 'errors': errors}
    metadata_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta))
    if len(models) > 1:
        raise SystemExit(f'served model changed during the run: {models}')
    if len(final) != len(rows):
        raise SystemExit(f'incomplete: {len(final)}/{len(rows)} rows')
    if errors:
        raise SystemExit(f'{errors} inference requests failed; inspect errors before retrying')


if __name__ == '__main__':
    main()
