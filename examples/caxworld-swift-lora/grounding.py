"""Run a paired ScreenSpot-Pro grounding check against two active model Jobs."""

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from dataset1 import IMAGE_PROCESSOR_KWARGS


def point_from_message(message):
    calls = message.get('tool_calls') or []
    if calls:
        if not isinstance(calls, list) or len(calls) != 1:
            return None
        try:
            function = calls[0]['function']
            if function['name'] != 'cu':
                return None
            action = json.loads(function['arguments'])['args']
        except (ValueError, KeyError, TypeError):
            return None
        if not isinstance(action, list) or len(action) != 3 or action[0] != 'click':
            return None
        point = action[1:]
    else:
        text = message.get('content') or ''
        if not isinstance(text, str):
            return None
        text = text.strip()
        if text.startswith('```') and text.endswith('```'):
            text = text.partition('\n')[2][:-3].strip()
        native_call = re.fullmatch(
            r'<tool_call>\s*<function=cu>\s*<parameter=args>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>',
            text, re.DOTALL,
        )
        if native_call:
            try:
                action = json.loads(native_call[1])
            except ValueError:
                return None
            if not isinstance(action, list) or len(action) != 3 or action[0] != 'click':
                return None
            point = action[1:]
        else:
            try:
                point = json.loads(text)
            except ValueError:
                return None
    if not isinstance(point, list) or len(point) != 2:
        return None
    if not all(type(value) is int or (isinstance(value, str) and re.fullmatch(r'[0-9]{1,4}', value)) for value in point):
        return None
    x, y = map(int, point)
    return (x, y) if 0 <= x <= 1000 and 0 <= y <= 1000 else None


def pixel_point(point, width, height):
    x, y = point
    return x * width / 1000, y * height / 1000


def chat(cli, job_id, request, payload):
    request.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    response = subprocess.run(
        [cli, 'job', 'chat', job_id, '--spec', str(request), '--timeout-seconds', '120', '--json'],
        check=True, capture_output=True, text=True, timeout=140,
    )
    message = json.loads(response.stdout)['choices'][0]['message']
    return point_from_message(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--base-job', required=True)
    parser.add_argument('--lora-job', required=True)
    parser.add_argument('--base-model', required=True, help='Served model name of the base Job')
    parser.add_argument('--lora-model', required=True, help='Served model name of the LoRA Job')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--confirm-paid', action='store_true')
    args = parser.parse_args()
    if not args.confirm_paid or args.base_job == args.lora_job or args.output.exists():
        parser.error('Confirm the inference costs, select two distinct Jobs and use a fresh output path')
    raw = args.annotations.read_bytes()
    samples = json.loads(raw)
    ids = [sample['id'] for sample in samples]
    if not ids or len(ids) != len(set(ids)):
        parser.error('Expected a nonempty annotation list with unique sample IDs')
    images = args.images.resolve(strict=True)
    rows = []
    os.umask(0o077)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory, args.output.open('x', encoding='utf-8') as output:
        request = Path(directory) / 'chat.json'
        for sample in samples:
            path = (images / sample['img_filename']).resolve(strict=True)
            if not path.is_relative_to(images):
                raise ValueError('Image must be under --images')
            screenshot = path.read_bytes()
            if screenshot.startswith(b'\x89PNG\r\n\x1a\n'):
                media_type = 'png'
            elif screenshot.startswith(b'\xff\xd8\xff'):
                media_type = 'jpeg'
            else:
                raise ValueError('Expected original PNG or JPEG benchmark image')
            width, height = sample['img_size']
            left, top, right, bottom = sample['bbox']
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError('Invalid benchmark bounding box')
            url = f'data:image/{media_type};base64,' + base64.b64encode(screenshot).decode('ascii')
            prompt = ('Locate the requested target in the screenshot. Return one point as [x,y], '
                      'with each coordinate an integer in 0–1000 relative to the full image.\n'
                      + sample['instruction'])
            payload = {'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': prompt},
            ]}], 'temperature': 0, 'max_tokens': 128, 'chat_template_kwargs': {'enable_thinking': False},
                       'mm_processor_kwargs': IMAGE_PROCESSOR_KWARGS}
            row = {'id': sample['id'], 'image_sha256': hashlib.sha256(screenshot).hexdigest()}
            for role, job_id, model in (('base', args.base_job, args.base_model), ('lora', args.lora_job, args.lora_model)):
                point = chat(os.environ.get('EL', 'el'), job_id, request, payload | {'model': model})
                pixels = pixel_point(point, width, height) if point is not None else None
                correct = pixels is not None and left <= pixels[0] <= right and top <= pixels[1] <= bottom
                row[role] = {'point': point, 'pixels': pixels, 'correct': correct}
            rows.append(row)
            print(json.dumps(row), file=output, flush=True)
        summary = {'annotations_sha256': hashlib.sha256(raw).hexdigest(), 'cases': len(rows),
                   'base_job': args.base_job, 'lora_job': args.lora_job}
        for role in ('base', 'lora'):
            hits = sum(row[role]['correct'] for row in rows)
            summary[role] = {'hits': hits, 'accuracy': hits / len(rows),
                             'invalid': sum(row[role]['point'] is None for row in rows)}
        summary['delta'] = summary['lora']['accuracy'] - summary['base']['accuracy']
        print(json.dumps({'summary': summary}), file=output)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
