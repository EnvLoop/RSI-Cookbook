import base64
import hashlib
import io
import json
import os
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

SOURCE_URI = os.environ.get('RSI_CAXWORLD_SOURCE_URI', 'envloop://datasets/example/caxworld-sft-demo@v1')
SOURCE_PIN = os.environ.get(
    'RSI_CAXWORLD_SOURCE_MANIFEST_SHA256',
    '0000000000000000000000000000000000000000000000000000000000000000',
)
SOURCE_SHA = os.environ.get(
    'RSI_CAXWORLD_SOURCE_ARCHIVE_SHA256',
    '0000000000000000000000000000000000000000000000000000000000000000',
)
SEED = 17
MAX_CONTEXT = 8192
SYSTEM = (
    'Predict the next desktop action from the task, recent actions, and screenshot. '
    'Reply with only one JSON array of strings, containing the cu arguments. '
    'The first string is the command, e.g. click, double_click, key, type, screenshot, or wait. '
    'For pointer coordinates, use the original screen pixels and dimensions stated in the prompt.'
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def member_bytes(archive, member):
    if not member.isfile():
        raise ValueError(f'Expected a regular archive member: {member.name}')
    with archive.extractfile(member) as stream:
        return stream.read()


def read_split(archive, split):
    members = {}
    for member in archive:
        parts = PurePosixPath(member.name).parts
        if member.isfile() and len(parts) == 6 and parts[1:5] == ('data', 'mdist_C', split + '_s0', 'bundle-000'):
            if parts[-1] in members:
                raise ValueError(f'Duplicate split member: {parts[-1]}')
            members[parts[-1]] = member
    rows = [json.loads(line) for line in member_bytes(archive, members['B.jsonl']).splitlines()]
    shards = {}
    for name in sorted(members):
        if name.endswith('.tar'):
            shards[name] = member_bytes(archive, members[name])
        elif name.endswith('.tar.part00'):
            shard = name.removesuffix('.part00')
            parts = sorted(item for item in members if item.startswith(shard + '.part'))
            if parts != [f'{shard}.part{index:02}' for index in range(len(parts))] or shard in shards:
                raise ValueError(f'Invalid shard parts: {shard}')
            shards[shard] = b''.join(member_bytes(archive, members[part]) for part in parts)
    images = {}
    for shard, raw in shards.items():
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as packed:
            for member in packed:
                if member.isfile():
                    name = PurePosixPath(member.name).name
                    ref = f'{shard}#{name}'
                    image = member_bytes(packed, member)
                    if ref in images or digest(image) != PurePosixPath(name).stem:
                        raise ValueError(f'Invalid screenshot member: {ref}')
                    images[ref] = image
    return rows, images


def parse_action(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.partition('\n')[2][:-3].strip()
    try:
        action = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if isinstance(action, list) and action and all(isinstance(arg, str) for arg in action):
        return action
    return None


def call_args(call):
    function = call['function']
    args = json.loads(function['arguments'])['args']
    if function['name'] != 'cu' or not args or not all(isinstance(arg, str) for arg in args):
        raise ValueError('Expected CaxWorld cu arguments')
    return args


def project(row, images, split):
    meta = row['meta']
    observations = [block['image'] for turn in row['prompt'] if isinstance(turn['content'], list)
                    for block in turn['content'] if block['type'] == 'image']
    if observations != row['images']:
        raise ValueError('Ordered screenshot references disagree with the prompt')
    if not observations:
        return None
    image = images[observations[-1]]
    from PIL import Image
    with Image.open(io.BytesIO(image)) as screenshot:
        screenshot = screenshot.convert('RGB')
        screenshot.thumbnail((768, 768), Image.Resampling.LANCZOS)
        with io.BytesIO() as output:
            screenshot.save(output, 'JPEG', quality=80)
            encoded = base64.b64encode(output.getvalue()).decode('ascii')
    instruction = '\n'.join(block['text'] for turn in row['prompt'] if turn['role'] == 'user'
                            for block in turn['content'] if block['type'] == 'text')
    history = [call_args(call) for turn in row['prompt'] for call in turn.get('tool_calls', [])]
    calls = row['completion'][0]['tool_calls']
    if len(row['completion']) != 1 or len(calls) != 1:
        raise ValueError('Expected a single next action')
    target = call_args(calls[0])
    width, height = meta['W'], meta['H']
    prompt = (f'Task\n{instruction}\n\nOriginal screen: {width}x{height} pixels.\n'
              f'Recent actions: {json_bytes(history[-4:]).decode()}\n'
              'Latest screenshot follows. What is the next cu action?')
    return {
        'id': digest(json_bytes([SEED, split, meta['task'], meta['group_id'], meta['call_idx'], observations[-1]])),
        'task': meta['task'], 'width': width, 'height': height, 'image_sha': digest(image),
        'image': encoded, 'prompt': prompt, 'target': target,
    }


def load_cases(source, per_task):
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA:
            raise ValueError('Source archive SHA-256 differs from the pinned CaxWorld version')
    splits = {}
    with tarfile.open(source, mode='r:') as archive:
        for split in ('validation', 'train'):
            rows, images = read_split(archive, split)
            cases = [case for row in rows if (case := project(row, images, split)) is not None]
            if len({case['id'] for case in cases}) != len(cases):
                raise ValueError(f'Duplicate example identity in {split}')
            splits[split] = sorted(cases, key=lambda case: case['id'])
    validation = defaultdict(list)
    for case in splits['validation']:
        validation[case['task']].append(case)
    if len(validation) < 2 or any(len(cases) < per_task for cases in validation.values()):
        raise ValueError('Insufficient held-out examples for the requested task-balanced evaluation')
    heldout_tasks = set(validation)
    heldout_images = {case['image_sha'] for case in splits['validation']}
    if heldout_tasks & {case['task'] for case in splits['train']}:
        raise ValueError('Source tasks overlap between training and validation')
    train = [case for case in splits['train'] if case['image_sha'] not in heldout_images]
    if not train:
        raise ValueError('No train examples after the screenshot overlap check')
    return train, [case for task in sorted(validation) for case in validation[task][:per_task]]


def messages(case, image):
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': [{'type': 'text', 'text': case['prompt']}, image]},
    ]


def training_dataset(cases, target, source_commit):
    relative = Path('train/records.jsonl')
    records = target / 'files' / relative
    records.parent.mkdir(parents=True)
    with records.open('wb') as stream:
        for case in cases:
            row = {
                'images': [case['image']], 'prompt': messages(case, {'type': 'image'}),
                'completion': [{'role': 'assistant', 'content': json_bytes(case['target']).decode()}],
            }
            stream.write(json_bytes(row) + b'\n')
    return dataset_manifest(records, relative, source_commit, 'caxworld-swift-actions')


def dataset_manifest(records, relative, source_commit, name):
    with records.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'schema': 'envloop.dataset-records/v3',
        'dataset': {'namespace': 'cookbook', 'name': name, 'version': checksum[:24], 'type': 'record'},
        'config': 'default', 'splits': {'train': relative.as_posix()}, 'format': 'jsonl',
        'files': [{'path': relative.as_posix(), 'size': records.stat().st_size, 'sha256': checksum}],
        'source': {'repository': 'https://github.com/EnvLoop/RSI-Cookbook', 'commit': source_commit},
    }


def native_training_dataset(source, target, source_commit):
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA:
            raise ValueError('Source archive SHA-256 differs from the pinned CaxWorld version')
    with tarfile.open(source, mode='r:') as archive:
        rows, images = read_split(archive, 'train')
    with tarfile.open(source, mode='r:') as archive:
        validation, validation_images = read_split(archive, 'validation')
    if {row['meta']['task'] for row in rows} & {row['meta']['task'] for row in validation}:
        raise ValueError('Source tasks overlap between training and validation')
    validation_digests = {PurePosixPath(ref.split('#', 1)[1]).stem for ref in validation_images}
    inventory = {}
    traces = []
    for row in rows:
        if row['meta']['coord'] != 'norm1000':
            raise ValueError('Expected source actions in normalized coordinates')
        refs = []
        messages = []
        for message in row['prompt'] + row['completion']:
            blocks = message['content']
            if isinstance(blocks, list):
                parts = []
                for block in blocks:
                    if block['type'] == 'text':
                        parts.append(block['text'])
                    elif block['type'] == 'image':
                        refs.append(block['image'])
                        parts.append('<image>')
                    else:
                        raise ValueError(f"Unsupported CaxWorld block: {block['type']}")
                message = {**message, 'content': '\n'.join(parts)}
            messages.append(message)
        if refs != row['images']:
            raise ValueError('Ordered screenshot references disagree with conversation')
        digests = []
        for ref in refs:
            raw = images[ref]
            checksum = PurePosixPath(ref.split('#', 1)[1]).stem
            if checksum in validation_digests:
                raise ValueError('A training screenshot appears in the source validation split')
            if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('Expected original PNG in the CaxWorld screenshot inventory')
            inventory[checksum] = raw
            digests.append(checksum)
        traces.append({'messages': messages, 'tools': row['tools'], 'images': digests})
    relative = Path('train/records.jsonl')
    records = target / 'files' / relative
    records.parent.mkdir(parents=True, exist_ok=True)
    with records.open('xb') as stream:
        entries = ({'png_sha256': key, 'png_base64': base64.b64encode(raw).decode('ascii')}
                   for key, raw in sorted(inventory.items()))
        for group in (entries, traces):
            for entry in group:
                line = json_bytes(entry)
                if len(line) > 1024 * 1024:
                    raise ValueError('A trace or PNG exceeds the Dataset JSONL row limit')
                stream.write(line + b'\n')
    stats = {'train_rows': len(traces), 'unique_pngs': len(inventory),
             'screenshot_references': sum(len(trace['images']) for trace in traces),
             'source_max_tokens': max(row['meta']['total_tokens'] for row in rows)}
    return dataset_manifest(records, relative, source_commit, 'caxworld-swift-tool-traces'), stats


def action_score(prediction, target, width, height):
    command = bool(prediction and prediction[0] == target[0])
    exact = prediction == target
    close = exact
    if command and len(prediction) == len(target) and target[0] in {'click', 'double_click', 'move', 'drag'}:
        positions = 4 if target[0] == 'drag' else 2
        if len(target) > positions and prediction[positions + 1:] == target[positions + 1:]:
            try:
                errors = [abs(int(predicted) - int(reference)) / (width if index % 2 == 0 else height)
                          for index, (predicted, reference) in enumerate(zip(prediction[1:positions + 1], target[1:positions + 1]))]
                close = all(error <= 0.025 for error in errors)
            except ValueError:
                pass
    return {'action': int(close), 'command': int(command), 'exact': int(exact), 'valid_json': int(prediction is not None)}
