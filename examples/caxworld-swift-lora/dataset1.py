"""Verify CAxWorld Dataset 1 as delivered by its producer without rewriting it."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

PREFIX = 'zhanglezhong/caxworld/train/v4/'
SPLITS = {'train': (20000, 6875), 'validation': (765, 765)}
CONTEXT = 32768
MIN_PIXELS = 65536
MAX_PIXELS = 1048576
IMAGE_PROCESSOR_KWARGS = {'size': {'shortest_edge': MIN_PIXELS, 'longest_edge': MAX_PIXELS}}
IMAGE_NAME = re.compile(r'images/(shard-[0-9]{5}\.tar)#([a-f0-9]{64})\.png')
SHARDS = tuple(f'shard-{index:05}.tar' for index in range(12))
R2_SPLITS = {'train': (529463179, 'd87efc67685243e74d084d9d9ff4d439-64'),
             'validation': (20281686, '4e73801ea34fe8ea83479d2468c28024-3')}
MODEL = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
MICRO_BATCH = 1
GLOBAL_BATCH = 32
TRAIN_PROFILES = {'h200-2': ('H200', 2), 'h200-4': ('H200', 4), 'h200-8': ('H200', 8), 'h100-8': ('H100', 8)}
DEFAULT_TRAIN_PROFILE = 'h200-4'
GPU_PREFERENCE = ('h200-8', 'h100-8', 'h200-4')
MIN_VRAM_MIB = {'H200': 130 * 1024, 'H100': 79 * 1024}
INVENTORY_MAX_AGE_SECONDS = 120
TRAIN_EPOCHS = 2
TRAIN_STEPS = TRAIN_EPOCHS * SPLITS['train'][0] // GLOBAL_BATCH
EVAL_STEPS = TRAIN_STEPS // 10
ABLATION_STEPS = 10
ABLATION_TIMEOUT_SECONDS = 5400
DATASET_URI = 'envloop://datasets/cookbook/caxworld-v4-dataset1@r2-4a06e1a30393da88caa10fa3'
DATASET_MANIFEST_SHA256 = 'b1f23ad86697556338c1dcbd83d08d5eb14294c2e9dbf60920cb7ebe64672138'
RUNNER = 'envloop/bash@bbffa52d07d411d5872a37bf3e5d77518fbe18a5'


def private_file(filename, flags):
    return os.open(filename, flags, mode=0o600)


def select_train_profile(inventory, now, requested=None):
    observed = datetime.fromisoformat(inventory['observed_at'])
    if observed.tzinfo is None or not -5 <= (now - observed).total_seconds() <= INVENTORY_MAX_AGE_SECONDS:
        raise ValueError('GPU inventory must have been checked within the last 120 seconds')
    candidates = GPU_PREFERENCE if requested is None else (requested,)
    for profile in candidates:
        gpu_type, gpus = TRAIN_PROFILES[profile]
        if any(
            row['gpu_type'] == gpu_type and row['gpus'] == gpus and row['offers'] > 0
            and isinstance(row['min_vram_mib'], (int, float))
            and row['min_vram_mib'] >= MIN_VRAM_MIB[gpu_type]
            for row in inventory['shapes']
        ):
            return profile
    raise ValueError('No live single-node GPU offer meets a supported training profile')


def training_parameters(gpus, model_download_transport='auto', *, ablation_microbatch=None):
    microbatch = MICRO_BATCH if ablation_microbatch is None else ablation_microbatch
    accumulation, remainder = divmod(GLOBAL_BATCH, gpus * microbatch)
    if remainder or accumulation < 1:
        raise ValueError('The GPU count and microbatch must divide the global batch of 32')
    return {
        'trainer': 'swift', 'swift_model_type': 'qwen3_5', 'swift_template': 'qwen3_8',
        'swift_tool_traces': True, 'model': MODEL, 'model_revision': MODEL_REVISION,
        'model_download_transport': model_download_transport,
        'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS, 'enable_thinking': False,
        'seed': 17, 'max_length': CONTEXT, 'max_steps': TRAIN_STEPS if ablation_microbatch is None else ABLATION_STEPS,
        'per_device_train_batch_size': microbatch, 'gradient_accumulation_steps': accumulation,
        'save_steps': 1, 'swift_eval_steps': EVAL_STEPS if ablation_microbatch is None else 0,
        'gradient_checkpointing': True,
        'lora_rank': 16, 'lora_alpha': 32, 'target_modules': ['q_proj', 'v_proj'],
        'learning_rate': 0.0002, 'lr_scheduler': 'cosine', 'warmup_ratio': 0.05,
    }


def training_spec(recipe, revision, profile=DEFAULT_TRAIN_PROFILE, model_download_transport='auto', *,
                  ablation_microbatch=None):
    if not re.fullmatch(r'envloop/train-sft@[a-f0-9]{64}', recipe):
        raise ValueError('Supply the published, digest-pinned SFT Recipe')
    dataset = {'uri': DATASET_URI, 'manifest_sha256': DATASET_MANIFEST_SHA256, 'config': 'default'}
    gpu_type, gpus = TRAIN_PROFILES[profile]
    inputs = {'train_dataset': dataset | {'split': 'train'}}
    if ablation_microbatch is None:
        inputs['eval_dataset'] = dataset | {'split': 'validation'}
    timeout = 86400 if ablation_microbatch is None else ABLATION_TIMEOUT_SECONDS
    params = training_parameters(gpus, model_download_transport, ablation_microbatch=ablation_microbatch)
    return {
        'schema': 'envloop.job/v2', 'type': 'train', 'name': 'caxworld-dataset1-qwen38-swift',
        'runner': RUNNER, 'recipe': recipe, 'repeat': 1,
        'resources': {'gpu_type': gpu_type, 'gpus': gpus, 'cpus': 32, 'memory_mb': 262144,
                      'storage_mb': 307200, 'shm_mb': 65536},
        'inputs': inputs,
        'outputs': {'model': 'cookbook/caxworld-qwen38-27b-dataset1-lora', 'revision': revision},
        'params': params | {'timeout_seconds': timeout, 'max_retries': 0},
    }


def replay_request(root, index, served_model):
    from envloop_recipe.engines.data.qwen_tool_chat import completion_request

    with (root / 'validation.jsonl').open(encoding='utf-8') as stream:
        line = next(islice(stream, index - 1, index), None)
    if line is None:
        raise ValueError(f'Validation row {index} is missing')
    row = json.loads(line)
    with ExitStack() as stack:
        archives = {}
        seen = []

        def resolve_image(ref):
            match = IMAGE_NAME.fullmatch(ref)
            if match is None:
                raise ValueError('Unexpected image reference')
            shard, digest = match.groups()
            if shard not in archives:
                archives[shard] = stack.enter_context(tarfile.open(root / shard, 'r:'))
            member = archives[shard].getmember(f'{digest}.png')
            if not member.isfile():
                raise ValueError('Expected a regular PNG member')
            with archives[shard].extractfile(member) as media:
                raw = media.read()
            if not raw.startswith(b'\x89PNG\r\n\x1a\n') or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('Original PNG failed checksum verification')
            seen.append(ref)
            return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(raw).decode()}}

        request = completion_request(row, resolve_image)
        if seen != row['images']:
            raise ValueError('The rendered image sequence differs from the original record')
    return request | {'model': served_model, 'temperature': 0, 'max_tokens': 1024,
                      'mm_processor_kwargs': IMAGE_PROCESSOR_KWARGS}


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
    parser.add_argument('--train-recipe')
    parser.add_argument('--train-profile', choices=TRAIN_PROFILES)
    parser.add_argument('--gpu-inventory', type=Path, help='Fresh single-node offers from gpu_inventory.py')
    parser.add_argument('--model-download-transport', choices=('auto', 'http'), default='auto')
    parser.add_argument('--ablation-microbatch', type=int, choices=(1, 2),
                        help='Set the per-GPU microbatch for a ten-optimizer-step run')
    parser.add_argument('--revision')
    parser.add_argument('--render-request', type=Path)
    parser.add_argument('--validation-row', type=int)
    parser.add_argument('--served-model')
    args = parser.parse_args()
    if sum(bool(mode) for mode in (args.show_settings, args.train_recipe, args.render_request)) > 1:
        parser.error('Choose only one operation')
    if args.ablation_microbatch is not None and not (args.train_recipe or args.show_settings):
        parser.error('--ablation-microbatch requires --train-recipe or --show-settings')
    if args.train_profile == 'h200-2' and args.ablation_microbatch is None:
        parser.error('The h200-2 profile requires --ablation-microbatch')
    if args.train_recipe:
        if not args.revision:
            parser.error('--train-recipe requires a unique --revision')
        if args.gpu_inventory is None:
            parser.error('--train-recipe requires a fresh --gpu-inventory')
        try:
            inventory = json.loads(args.gpu_inventory.read_text(encoding='utf-8'))
            profile = select_train_profile(inventory, datetime.now(timezone.utc), args.train_profile)
            provider, observed_at = inventory['provider'], inventory['observed_at']
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(f'Selected {profile} from {provider} offers observed at {observed_at}', file=sys.stderr)
        spec = training_spec(args.train_recipe, args.revision, profile, args.model_download_transport,
                             ablation_microbatch=args.ablation_microbatch)
        print(json.dumps({'spec': spec}, indent=2))
        return
    if args.render_request:
        if not args.directory or not args.validation_row or args.validation_row < 1 or not args.served_model:
            parser.error('--render-request requires --directory, --validation-row and --served-model')
        request = replay_request(args.directory, args.validation_row, args.served_model)
        with open(args.render_request, 'x', encoding='utf-8', opener=private_file) as stream:
            json.dump(request, stream, ensure_ascii=False)
        return
    if args.show_settings:
        if args.directory or args.manifest or args.package_r2_snapshot:
            parser.error('--show-settings is an independent read-only operation')
        gpu_type, gpus = TRAIN_PROFILES[args.train_profile or DEFAULT_TRAIN_PROFILE]
        params = training_parameters(gpus, args.model_download_transport, ablation_microbatch=args.ablation_microbatch)
        settings = {'train': {'resources': {'gpu_type': gpu_type, 'gpus': gpus}, 'params': params},
                    'inference': {'params': {'max_model_len': CONTEXT},
                                  'mm_processor_kwargs': IMAGE_PROCESSOR_KWARGS,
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
