"""Build the frozen MuirBench train/dev/test assets from a pinned HF revision.

Reads the parquet shards of ``MUIRBENCH/MUIRBENCH`` at an exact revision
(downloading them only when --shards is not given), groups items by shared image
bytes / counterpart link, draws task-stratified group-atomic splits and writes:

  OUT/manifest.json                 revision, license, sizes, seed, hashes, stats
  OUT/splits/{train,dev,test}.jsonl idx/group/task/n_images (no answers)
  OUT/dataset.json, OUT/dataset/train.jsonl      training-only envloop.dataset/v1
  OUT/dev-eval.json, OUT/dev-eval/dev.jsonl      independent development Dataset
  OUT/eval/{dev,test}.requests.jsonl            chat bodies without labels
  OUT/eval/dev.labels.jsonl                     dev labels (used for tuning)
  OUT/private/test.labels.jsonl                 test labels: seal, never read while tuning
  OUT/report.json                               image-count / context-length distribution

The test split never enters the SFT dataset. Run with --plan for an offline summary.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

DEFAULT_SIZES = {'train': 240, 'dev': 100, 'test': 200}
DEFAULT_SEED = 'muirbench-qwen4-v1'
MAX_SIDE = 640
JPEG_QUALITY = 90
SHARDS = 5


def shard_url(item_index: int) -> str:
    return (f'https://huggingface.co/datasets/{core.HF_REPO}/resolve/{core.HF_REVISION}'
            f'/data/test-{item_index:05d}-of-{SHARDS:05d}.parquet')


def fetch_shards(dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for item_index in range(SHARDS):
        path_value = dest / f'test-{item_index}.parquet'
        if not path_value.exists():
            urllib.request.urlretrieve(shard_url(item_index), path_value)
        paths.append(path_value)
    return paths


def sha256_file(path_value: Path) -> str:
    hash_state = hashlib.sha256()
    with open(path_value, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hash_state.update(chunk)
    return hash_state.hexdigest()


def load_items(shards: list[Path]) -> tuple[list[dict[str, Any]], dict[str, list[bytes]]]:
    import pyarrow.parquet as pq
    items: list[dict[str, Any]] = []
    raw: dict[str, list[bytes]] = {}
    for path_value in shards:
        for record in pq.read_table(path_value).to_pylist():
            blobs = [element['bytes'] for element in record['image_list']]
            items.append({
                'idx': record['idx'], 'task': record['task'], 'image_relation': record['image_relation'],
                'image_type': record['image_type'], 'question': record['question'],
                'options': list(record['options']), 'answer': record['answer'],
                'counterpart_idx': record['counterpart_idx'],
                'image_sha256': [hashlib.sha256(second_value).hexdigest() for second_value in blobs],
            })
            raw[record['idx']] = blobs
    return items, raw


def reencode(blob: bytes) -> tuple[bytes, tuple[int, int]]:
    from PIL import Image
    im = Image.open(io.BytesIO(blob)).convert('RGB')
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=JPEG_QUALITY)
    return buf.getvalue(), im.size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--shards', type=Path, nargs='*', help='local parquet shards (else downloaded at the pinned revision)')
    ap.add_argument('--cache', type=Path, default=Path('outputs/hf-cache'))
    ap.add_argument('--seed', default=DEFAULT_SEED)
    ap.add_argument('--train', type=int, default=DEFAULT_SIZES['train'])
    ap.add_argument('--dev', type=int, default=DEFAULT_SIZES['dev'])
    ap.add_argument('--test', type=int, default=DEFAULT_SIZES['test'])
    ap.add_argument('--tokenizer-json', type=Path, help='pinned tokenizer-compat/tokenizer.json for exact text token counts')
    ap.add_argument('--plan', action='store_true')
    arguments = ap.parse_args()
    sizes = {'train': arguments.train, 'dev': arguments.dev, 'test': arguments.test}
    if arguments.plan:
        print(json.dumps({'hf_repo': core.HF_REPO, 'hf_revision': core.HF_REVISION,
                          'license': core.HF_LICENSE, 'sizes': sizes, 'seed': arguments.seed,
                          'max_image_side': MAX_SIDE, 'max_group_items': core.MAX_GROUP_ITEMS}, indent=2))
        return
    if arguments.output is None:
        ap.error('--output is required unless --plan is set')
    shards = list(arguments.shards) if arguments.shards else fetch_shards(arguments.cache)
    items, raw = load_items(shards)
    groups = core.build_groups(items)
    selection = core.select_splits(items, groups, sizes, arguments.seed)
    leak = core.assert_no_leakage(items, groups, selection)
    by_idx = {item_index['idx']: item_index for item_index in items}
    count_text: Callable[[str], int] | None = None
    if arguments.tokenizer_json:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(arguments.tokenizer_json))

        def count_text(text_value: str) -> int:
            return len(tok.encode(text_value).ids)

    out = arguments.output
    out.mkdir(parents=True, exist_ok=False)
    for difference_value in ('splits', 'eval', 'private', 'dataset'):
        (out / difference_value).mkdir()

    sft: dict[str, list[dict[str, Any]]] = {'train': [], 'dev': []}
    reqs: dict[str, list[dict[str, Any]]] = {'dev': [], 'test': []}
    labels: dict[str, list[dict[str, Any]]] = {'dev': [], 'test': []}
    rows: dict[str, list[dict[str, Any]]] = {split_value: [] for split_value in core.SPLITS}
    for split in core.SPLITS:
        for idx in selection[split]:
            it = by_idx[idx]
            enc = [reencode(second_value) for second_value in raw[idx]]
            b64 = [base64.b64encode(error[0]).decode() for error in enc]
            sizes_px = [error[1] for error in enc]
            row = {'idx': idx, 'group': groups[idx], 'task': it['task'], 'n_images': len(enc),
                   'answer': it['answer'], 'n_options': len(it['options']),
                   'est_tokens': core.estimate_tokens(it, sizes_px, count_text)}
            rows[split].append(row)
            if split in sft:
                sft[split].append(core.sft_record(it, b64))
            if split in reqs:
                uris = ['data:image/jpeg;base64,' + element for element in b64]
                reqs[split].append({'id': idx, 'request': core.eval_request(it, uris)})
                labels[split].append({'id': idx, 'answer': it['answer'], 'task': it['task'],
                                      'group': groups[idx], 'n_options': len(it['options'])})
    for split in core.SPLITS:
        core.write_jsonl(str(out / 'splits' / f'{split}.jsonl'),
                         ({field_name: record[field_name] for field_name in ('idx', 'group', 'task', 'n_images')} for record in rows[split]))

    core.write_jsonl(str(out / 'dataset' / 'train.jsonl'), sft['train'])
    (out / 'dev-eval').mkdir(parents=True, exist_ok=True)
    core.write_jsonl(str(out / 'dev-eval' / 'dev.jsonl'), sft['dev'])
    for split in ('dev', 'test'):
        core.write_jsonl(str(out / 'eval' / f'{split}.requests.jsonl'), reqs[split])
    core.write_jsonl(str(out / 'eval' / 'dev.labels.jsonl'), labels['dev'])
    core.write_jsonl(str(out / 'private' / 'test.labels.jsonl'), labels['test'])

    report: dict[str, Any] = {split_value: core.distribution(rows[split_value]) for split_value in core.SPLITS}
    report['token_estimate_note'] = (
        f'images re-encoded to max side {MAX_SIDE}; image tokens = Qwen4 processor smart_resize rule '
        '(patch 16 x merge 2, +2 markers); text tokens = '
        + ('pinned tokenizer-compat tokenizer' if count_text else 'chars/4') + ' + 12 template tokens; '
        'not a run of the remote-code processor')
    (out / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    manifest = {
        'schema': 'rsi-cookbook.muirbench-split/v1',
        'hf': {'repo': core.HF_REPO, 'revision': core.HF_REVISION, 'license': core.HF_LICENSE,
               'shards': [{'name': path_value.name, 'sha256': sha256_file(path_value)} for path_value in shards]},
        'seed': arguments.seed, 'sizes_requested': sizes,
        'sizes_actual': {split_value: len(selection[split_value]) for split_value in core.SPLITS},
        'groups_actual': {split_value: len({groups[item_index] for item_index in selection[split_value]}) for split_value in core.SPLITS},
        'max_group_items': core.MAX_GROUP_ITEMS, 'leakage_check': {'ok': True, **leak},
        'image_preprocess': {'max_side': MAX_SIDE, 'format': 'jpeg', 'quality': JPEG_QUALITY},
        'primary_metric': 'accuracy (exact option letter, invalid=wrong) on the test split',
        'split_files_sha256': {split_value: sha256_file(out / 'splits' / f'{split_value}.jsonl') for split_value in core.SPLITS},
        'private_test_labels_sha256': sha256_file(out / 'private' / 'test.labels.jsonl'),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    for split, name in (('train', 'dataset'), ('dev', 'dev-eval')):
        content = (out / name / f'{split}.jsonl').read_bytes()
        declaration = {
            'schema': 'envloop.dataset/v1',
            'dataset': {'name': 'envloop/cookbook-qwen4-muirbench' + ('' if split == 'train' else '-dev'),
                        'version': hashlib.sha256(content).hexdigest()[:32],
                        'type': 'record', 'format': 'jsonl'},
            'splits': {split: {'path': f'{split}.jsonl'}},
            'publication': {'private': True},
            'source': {'provider': 'huggingface', 'repository': f'https://huggingface.co/datasets/{core.HF_REPO}',
                       'commit': core.HF_REVISION},
        }
        (out / f'{name}.json').write_text(json.dumps(declaration, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(out), 'sizes': manifest['sizes_actual'],
                      'groups': manifest['groups_actual']}, indent=2))


if __name__ == '__main__':
    main()
