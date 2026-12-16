import base64
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from PIL import Image

SOURCE = 'https://huggingface.co/datasets/laolao77/MMDU'
REVISION = 'a57aeb8a75c9d283a94db9198737337c04156488'
BENCHMARK_IDS = (0, 2, 3, 31, 39, 40, 66, 102)
CHAT_BODY_LIMIT = 1024 * 1024
SOURCE_SHA256 = {
    'benchmark.json': '31dd8b7c15416bf22be86a4077e6b755b8adc48226f6ca6796129333385af080',
    'mmdu_pics.zip': 'f1255941ae0969bf9cfbda47e5301ebc6344a9f4549cbfbaa248c170fb08224d',
    'mmdu-45k.json': 'e8630099033b2c09dcc32486dd47872b7cc99f4e913efffde7212f9fa93d7725',
    'mmdu-45k_pics.zip': 'ee68f3bc547a0332ae44bb883a18a1ae00dae22aeb29df25a799c7eed6e16b16',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check_source(source):
    for name, expected in SOURCE_SHA256.items():
        with (source / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected SHA-256 for {name} at {SOURCE}@{REVISION}')


def stream_rows(path):
    decoder = json.JSONDecoder()
    with path.open(encoding='utf-8') as stream:
        if stream.read(1) != '[':
            raise ValueError('Expected an array of MMDU dialogues')
        buffer = ''
        while True:
            buffer = buffer.lstrip()
            if not buffer:
                buffer = stream.read(1024 * 1024).lstrip()
            if buffer.startswith(']'):
                if (buffer[1:] + stream.read()).strip():
                    raise ValueError('Unexpected trailing MMDU data')
                return
            try:
                row, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(1024 * 1024)
                if not chunk or len(buffer) > 16 * 1024 * 1024:
                    raise
                buffer += chunk
                continue
            yield row
            buffer = buffer[end:].lstrip()
            if not buffer:
                buffer = stream.read(1024 * 1024).lstrip()
            if buffer.startswith(','):
                buffer = buffer[1:]
            elif not buffer.startswith(']'):
                raise ValueError('Missing separator in MMDU data')


def images_for(row, archive):
    return [archive.read(path.lstrip('/')) for path in row['image']]


def turns_for(row):
    turns = []
    for index, turn in enumerate(row['conversations']):
        role, text = turn['from'], turn['value']
        if role != ('assistant' if index % 2 else 'user') or not text.strip():
            raise ValueError(f"Invalid dialogue turn in {row['id']}")
        content = []
        for part_index, part in enumerate(text.split('<ImageHere>')):
            if part_index:
                if role != 'user':
                    raise ValueError(f"Unexpected assistant image in {row['id']}")
                content.append({'type': 'image'})
            if part:
                content.append({'type': 'text', 'text': part})
        turns.append({'role': role, 'content': content})
    if len(turns) < 4 or len(turns) % 2:
        raise ValueError(f"Expected complete dialogue pairs in {row['id']}")
    if image_count(turns) != len(row['image']):
        raise ValueError(f"Image placeholders do not match {row['id']}")
    return turns


def image_count(turns):
    return sum(block['type'] == 'image' for turn in turns for block in turn['content'])


def encoded_images(images):
    return [base64.b64encode(raw).decode('ascii') for raw in images]


def image_url(raw):
    if raw.startswith(b'\xff\xd8\xff'):
        mime = 'image/jpeg'
    elif raw.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'image/png'
    elif raw.startswith(b'RIFF') and raw[8:12] == b'WEBP':
        mime = 'image/webp'
    else:
        raise ValueError('Unsupported MMDU image type')
    return f'data:{mime};base64,{base64.b64encode(raw).decode("ascii")}'


def resized_image(raw, edge):
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert('RGB')
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    with io.BytesIO() as target:
        image.save(target, format='JPEG', quality=85, optimize=True)
        return image_url(target.getvalue())


def inference_messages(turns, images):
    ordered = iter(images)
    return [
        {
            'role': turn['role'],
            'content': [
                block if block['type'] == 'text' else
                {'type': 'image_url', 'image_url': {'url': next(ordered)}}
                for block in turn['content']
            ],
        }
        for turn in turns
    ]


def bounded_messages(history, images):
    for edge in (None, 1024, 768, 512, 384):
        urls = [image_url(raw) if edge is None else resized_image(raw, edge) for raw in images]
        messages = inference_messages(history, urls)
        if len(json.dumps(messages, ensure_ascii=False).encode()) <= CHAT_BODY_LIMIT - 16384:
            return messages
    raise ValueError('MMDU question exceeds the inference request size limit')


def load_benchmark(source):
    with (source / 'benchmark.json').open(encoding='utf-8') as stream:
        rows = json.load(stream)
    selected = {row['id']: row for row in rows if row['id'] in BENCHMARK_IDS}
    cases = []
    with ZipFile(source / 'mmdu_pics.zip') as archive:
        excluded = {sha(archive.read(path)) for path in archive.namelist() if not path.endswith('/')}
        for dialogue_id in BENCHMARK_IDS:
            row = selected[dialogue_id]
            turns = turns_for(row)
            images = images_for(row, archive)
            midpoint = (len(turns) // 4) * 2
            for end in (midpoint, len(turns)):
                history = turns[:end - 1]
                reply = ''.join(block['text'] for block in turns[end - 1]['content'])
                cases.append({
                    'id': f'{dialogue_id}:{end // 2}',
                    'images': image_count(history),
                    'messages': bounded_messages(history, images[:image_count(history)]),
                    'reference': reply,
                })
    return cases, excluded


def prepare_train(source, destination, excluded, count):
    candidates = []
    for row in stream_rows(source / 'mmdu-45k.json'):
        turns = row['conversations']
        length = sum(len(turn['value']) for turn in turns)
        if 2 <= len(row['image']) <= 5 and 8 <= len(turns) <= 42 and 10000 <= length <= 27000:
            candidates.append((sha(str(row['id']).encode()), row['id']))
    wanted = dict((row_id, priority) for priority, row_id in sorted(candidates)[:count * 3])
    records = []
    used = set(excluded)
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(source / 'mmdu-45k_pics.zip') as archive:
        rows = [row for row in stream_rows(source / 'mmdu-45k.json') if row['id'] in wanted]
        for row in sorted(rows, key=lambda row: wanted[row['id']]):
            images = images_for(row, archive)
            image_digests = {sha(raw) for raw in images}
            if image_digests & used:
                continue
            turns = turns_for(row)
            records.append((row['id'], {'images': encoded_images(images), 'prompt': turns[:-1], 'completion': turns[-1:]}))
            used.update(image_digests)
            if len(records) == count:
                break
    if len(records) != count:
        raise ValueError(f'Expected {count} unique training dialogues')
    path = 'train/records.jsonl'
    raw = ''.join(json.dumps(record, ensure_ascii=False) + '\n' for _, record in records).encode()
    (destination / 'files' / 'train').mkdir(parents=True, exist_ok=True)
    (destination / 'files' / path).write_bytes(raw)
    (destination / 'selection.json').write_text(json.dumps([row_id for row_id, _ in records]) + '\n')
    return {
        'schema': 'envloop.dataset-records/v3',
        'dataset': {'namespace': 'cookbook', 'name': 'mmdu45k-vlm-sft', 'version': sha(raw)[:24], 'type': 'record'},
        'config': 'default', 'splits': {'train': path}, 'format': 'jsonl',
        'source': {'repository': SOURCE, 'commit': REVISION},
        'files': [{'path': path, 'size': len(raw), 'sha256': sha(raw)}],
    }


def word_f1(answer, reference):
    actual = Counter(re.findall(r'\w+', answer.casefold()))
    expected = Counter(re.findall(r'\w+', reference.casefold()))
    total = actual.total() + expected.total()
    return 2 * (actual & expected).total() / total if total else 0.0


def paired_scores(base, lora):
    if [result['id'] for result in base] != [result['id'] for result in lora]:
        raise ValueError('Base and LoRA must score the same questions in the same order')
    pairs = [
        {'id': before['id'], 'base': before['f1'], 'lora': after['f1'], 'delta': after['f1'] - before['f1']}
        for before, after in zip(base, lora, strict=True)
    ]
    return {'base_f1': mean(row['base'] for row in pairs), 'lora_f1': mean(row['lora'] for row in pairs),
            'delta': mean(row['delta'] for row in pairs), 'questions': pairs}
