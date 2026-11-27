"""Verify CAxWorld Dataset 1 as delivered by its producer without rewriting it."""

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

PREFIX = 'zhanglezhong/caxworld/train/v4/'
SPLITS = {'train': (20000, 6875), 'validation': (765, 765)}
CONTEXT = 32768
IMAGE_NAME = re.compile(r'images/(shard-[0-9]{5}\.tar)#([a-f0-9]{64})\.png')
SHARDS = tuple(f'shard-{index:05}.tar' for index in range(12))
R2_SPLITS = {'train': (529463179, 'd87efc67685243e74d084d9d9ff4d439-64'),
             'validation': (20281686, '4e73801ea34fe8ea83479d2468c28024-3')}
MODEL = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
TRAIN_GPUS = 8
MICRO_BATCH = 1
GRAD_ACCUMULATION = 4
TRAIN_EPOCHS = 2
TRAIN_STEPS = TRAIN_EPOCHS * SPLITS['train'][0] // (TRAIN_GPUS * MICRO_BATCH * GRAD_ACCUMULATION)
EVAL_STEPS = TRAIN_STEPS // 10


def training_parameters():
    return {
        'trainer': 'swift', 'swift_model_type': 'qwen3_5', 'swift_template': 'qwen3_8',
        'swift_tool_traces': True, 'model': MODEL, 'model_revision': MODEL_REVISION,
        'seed': 17, 'max_length': CONTEXT, 'max_steps': TRAIN_STEPS,
        'per_device_train_batch_size': MICRO_BATCH, 'gradient_accumulation_steps': GRAD_ACCUMULATION,
        'save_steps': 1, 'swift_eval_steps': EVAL_STEPS, 'gradient_checkpointing': True,
        'lora_rank': 16, 'lora_alpha': 32, 'target_modules': ['q_proj', 'v_proj'],
        'learning_rate': 0.0002, 'lr_scheduler': 'cosine', 'warmup_ratio': 0.05,
    }


def verify_objects(root, manifests):
    keys = {f'{PREFIX}datasets_last20sum/dataset1/{split}.jsonl': f'{split}.jsonl' for split in SPLITS}
    keys.update({f'{PREFIX}datasets/dataset1/images/{shard}': shard for shard in SHARDS})
    declarations = {}
    for manifest in manifests:
        for entry in json.loads(manifest.read_text())['objects']:
            key = entry['key']
            if key in keys:
                content = (entry['size'], entry['sha256'])
                if key in declarations and declarations[key] != content:
                    raise ValueError(f'Conflicting checksums for {key}')
                declarations[key] = content
    missing = sorted(keys.keys() - declarations.keys())
    if missing:
        raise ValueError('Missing source manifest entries for ' + ', '.join(missing))
    for key, name in keys.items():
        source = root / name
        expected_size, expected_sha = declarations[key]
        with source.open('rb') as stream:
            actual_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if source.stat().st_size != expected_size or actual_sha != expected_sha:
            raise ValueError(f'Dataset 1 object integrity check failed for {key}')
    return {key: declarations[key][1] for key in sorted(keys)}


def verify_split(source, split, references):
    expected_count, expected_unique = SPLITS[split]
    tasks, rows, longest, count, text_only = set(), set(), 0, 0, 0
    with source.open('rb') as stream:
        for count, raw in enumerate(stream, 1):
            row = json.loads(raw)
            rows.add(hashlib.sha256(raw.rstrip(b'\r\n')).digest())
            meta = row['meta']
            length = row['tokens']['total']
            messages = row['prompt']
            completion = row['completion']
            calls = completion[0].get('tool_calls', []) if len(completion) == 1 else []
            if (meta['split'] != split or meta['coord'] != 'norm1000'
                    or not 0 < meta['loss_tokens'] <= length <= CONTEXT
                    or meta['total_tokens'] != length or meta['kept_calls'] > 20
                    or meta['kept_rounds_tokens'] > 20000 or meta['pixel_cap'] != 1048576
                    or len(messages) < 2 or [message['role'] for message in messages[:2]] != ['system', 'user']
                    or len(messages[0]['content']) != 2 or len(completion) != 1
                    or completion[0]['role'] != 'assistant' or len(calls) > 1
                    or (calls and calls[0]['function']['name'] != 'cu')
                    or (not calls and not completion[0]['content'].strip())):
                raise ValueError(f'Dataset 1 format or token check failed at {split}:{count}')
            text_only += not calls
            dropped = meta['dropped_calls']
            if dropped:
                expected = f'[Summary of earlier steps 1–{dropped} (screenshots not shown)]\n'
                if ([message['role'] for message in messages[2:4]] != ['user', 'tool']
                        or not messages[2]['content'][0]['text'].startswith(expected)
                        or meta['summary_K'] != dropped or meta['summary_tokens'] > 3000):
                    raise ValueError(f'Dataset 1 summary check failed at {split}:{count}')
            image_count = sum(block['type'] == 'image' for message in messages
                              if isinstance(message['content'], list) for block in message['content'])
            if image_count != len(row['images']):
                raise ValueError(f'Dataset 1 screenshot count differs at {split}:{count}')
            for reference in row['images']:
                match = IMAGE_NAME.fullmatch(reference)
                if not match or match[1] not in references:
                    raise ValueError(f'Dataset 1 screenshot reference is invalid at {split}:{count}')
                references[match[1]].add(match[2] + '.png')
            tasks.add(meta['task'])
            longest = max(longest, length)
    if (count, len(rows)) != (expected_count, expected_unique):
        raise ValueError(f'Dataset 1 {split} row counts differ: {(count, len(rows))}')
    return tasks, {'rows': count, 'unique_rows': len(rows), 'max_source_tokens': longest,
                   'text_only_completions': text_only}


def verify_dataset(root, manifests):
    objects = verify_objects(root, manifests)
    return verify_contents(root) | {'objects': objects}


def verify_contents(root):
    references = {shard: set() for shard in SHARDS}
    train_tasks, train = verify_split(root / 'train.jsonl', 'train', references)
    validation_tasks, validation = verify_split(root / 'validation.jsonl', 'validation', references)
    if train_tasks & validation_tasks:
        raise ValueError('Dataset 1 train and validation tasks overlap')
    images = 0
    for shard, expected in references.items():
        found = set()
        with tarfile.open(root / shard, 'r:') as archive:
            for member in archive:
                if not member.isfile() or not re.fullmatch(r'[a-f0-9]{64}\.png', member.name) or member.name in found:
                    raise ValueError(f'Unexpected member in Dataset 1 {shard}')
                with archive.extractfile(member) as stream:
                    if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                        raise ValueError(f'Invalid PNG in Dataset 1 {shard}')
                    stream.seek(0)
                    if hashlib.file_digest(stream, 'sha256').hexdigest() + '.png' != member.name:
                        raise ValueError(f'Dataset 1 PNG checksum differs in {shard}')
                found.add(member.name)
        if expected - found:
            raise ValueError(f'Dataset 1 screenshot is missing from {shard}')
        images += len(found)
    return {'train': train, 'validation': validation, 'png_files': images}


def package_r2_snapshot(root, image_manifest, output):
    """Build private, lossless Record Dataset assets from the exact R2 snapshot."""
    for split, (size, etag) in R2_SPLITS.items():
        source = root / f'{split}.jsonl'
        with source.open('rb') as stream:
            parts = [hashlib.md5(part, usedforsecurity=False).digest()
                     for part in iter(lambda: stream.read(8 * 1024**2), b'')]
        combined = hashlib.md5(b''.join(parts), usedforsecurity=False).hexdigest()
        if source.stat().st_size != size or f'{combined}-{len(parts)}' != etag:
            raise ValueError(f'Dataset 1 {split} differs from the pinned R2 object')
    hashes = {Path(entry['key']).name: (entry['size'], entry['sha256'])
              for entry in json.loads(image_manifest.read_text())['objects']
              if entry['key'].startswith(f'{PREFIX}datasets/dataset1/images/')}
    if set(hashes) != set(SHARDS):
        raise ValueError('Missing original Dataset 1 image shard hashes')
    for shard, (size, sha) in hashes.items():
        source = root / shard
        with source.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if source.stat().st_size != size or actual != sha:
            raise ValueError(f'Source image shard differs from its manifest: {shard}')
    stats = verify_contents(root)
    output.mkdir()
    revision = subprocess.check_output(['git', '-C', str(Path(__file__).parent), 'rev-parse', 'HEAD'], text=True).strip()
    source = {'repository': 'https://github.com/EnvLoop/envloop-cookbook', 'commit': revision}
    for name, splits in (('caxworld-v4-dataset1', SPLITS), ('caxworld-v4-dataset1-images', ('part1', 'part2'))):
        folder = output / name
        files = []
        for index, split in enumerate(splits):
            filename = f'{split}/records.jsonl'
            record_path = folder / 'files' / filename
            record_path.parent.mkdir(parents=True)
            if split in SPLITS:
                shutil.copyfile(root / f'{split}.jsonl', record_path)
            else:
                with record_path.open('w', encoding='ascii') as destination:
                    for shard in SHARDS[index * 6:(index + 1) * 6]:
                        size, digest = hashes[shard]
                        with (root / shard).open('rb') as stream:
                            offset = 0
                            for raw in iter(lambda: stream.read(512 * 1024), b''):
                                row = {'shard': shard, 'offset': offset, 'size': size, 'sha256': digest,
                                       'data': base64.b64encode(raw).decode('ascii')}
                                destination.write(json.dumps(row, separators=(',', ':')) + '\n')
                                offset += len(raw)
            with record_path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            files.append({'path': filename, 'size': record_path.stat().st_size, 'sha256': digest})
        version = hashlib.sha256(''.join(item['sha256'] for item in files).encode('ascii')).hexdigest()[:24]
        manifest = {'schema': 'envloop.dataset-records/v3', 'source': source, 'config': 'default',
                    'dataset': {'namespace': 'cookbook', 'name': name, 'version': version, 'type': 'record'},
                    'splits': {split: f'{split}/records.jsonl' for split in splits}, 'format': 'jsonl', 'files': files}
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--manifest', type=Path, action='append')
    parser.add_argument('--package-r2-snapshot', type=Path)
    parser.add_argument('--show-settings', action='store_true')
    args = parser.parse_args()
    if args.show_settings:
        if args.directory or args.manifest or args.package_r2_snapshot:
            parser.error('--show-settings is an independent read-only operation')
        settings = {'train': {'resources': {'gpu_type': 'H100', 'gpus': TRAIN_GPUS},
                              'params': training_parameters()},
                    'inference': {'params': {'max_model_len': CONTEXT},
                                  'chat_template_kwargs': {'enable_thinking': False}}}
        print(json.dumps(settings, indent=2))
        return
    if not args.directory or not args.manifest:
        parser.error('Dataset verification requires --directory and at least one --manifest')
    if args.package_r2_snapshot:
        if len(args.manifest) != 1:
            parser.error('R2 snapshot packaging expects one image shard manifest')
        stats = package_r2_snapshot(args.directory, args.manifest[0], args.package_r2_snapshot)
    else:
        stats = verify_dataset(args.directory, args.manifest)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
