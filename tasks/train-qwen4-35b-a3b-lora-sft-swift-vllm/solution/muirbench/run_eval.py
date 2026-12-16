"""Send the frozen MuirBench eval requests to a READY inference Job and save predictions.

  run_eval.py --job-id JOB --requests eval/dev.requests.jsonl --out preds/dev.base.jsonl \
              [--model NAME] [--concurrency 4] [--timeout-seconds 180]

The same requests file, sampling settings and ``--model`` rule must be used for the
base model and for an adapter run so the comparison is like for like. For an adapter,
pass the served adapter alias with ``--model``; the script records the model name that
actually answered (``usage``/``model`` of each response) and refuses to continue if the
served model changes mid-run. Uses only the public ``el`` CLI (``el job get`` /
``el job chat``); credentials come from the environment and are never printed.

Output rows: {"id", "text", "model", "usage"} or {"id", "error"}. The run is resumable:
ids already present in --out are skipped. ``<out>.meta.json`` records the requests
sha256, model, job id and counts, but never any credential.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core


def el_json(el: str, args: list[str], timeout: int) -> dict[str, Any]:
    process_result = subprocess.run([el, *args], capture_output=True, text=True, timeout=timeout)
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
    ap.add_argument('--job-id', required=True)
    ap.add_argument('--requests', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', help='served model/adapter alias (default: the Job base model)')
    ap.add_argument('--el', default='el')
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--timeout-seconds', type=int, default=180)
    ap.add_argument('--limit', type=int, help='only the first N requests (smoke tests)')
    ap.add_argument('--retry-errors', action='store_true', help='retry recorded failures on the same Job and request set')
    arguments = ap.parse_args()
    if arguments.concurrency < 1 or arguments.timeout_seconds < 1 or (arguments.limit is not None and arguments.limit < 1):
        ap.error('concurrency, timeout and limit must be positive')

    job = el_json(arguments.el, ['job', 'get', arguments.job_id, '--json'], 60)
    inf = job.get('inference') or {}
    if inf.get('service_status') != 'READY':
        raise SystemExit(f'inference service is not READY: {inf.get("service_status")!r}')
    model = arguments.model or inf.get('model')
    if not model:
        raise SystemExit('no model name available; pass --model')

    rows = core.read_jsonl(arguments.requests)
    if arguments.limit:
        rows = rows[:arguments.limit]
    expected_ids = {str(record['id']) for record in rows}
    if not rows or len(expected_ids) != len(rows):
        raise SystemExit('requests must have unique ids and contain at least one row')
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(str(out) + '.meta.json')
    identity = {'job_id': arguments.job_id, 'requests_sha256': sha256_file(arguments.requests),
                'requested_model': model, 'expected': len(rows)}
    previous = core.read_jsonl(str(out)) if out.exists() else []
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
        core.write_jsonl(str(out), previous)
    done = {str(record['id']) for record in previous}
    todo = [record for record in rows if str(record['id']) not in done]
    lock = threading.Lock()

    def one(row: dict[str, Any]) -> dict[str, Any]:
        body = {**row['request'], 'model': model}
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as stream:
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

    final = core.read_jsonl(str(out))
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
