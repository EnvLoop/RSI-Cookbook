"""Generate synthetic Qwen4 inputs locally without contacting EnvLoop."""

import argparse
import base64
import json
import struct
import subprocess
import zlib
from pathlib import Path
from uuid import uuid4


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload)
    return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', checksum)


def red_image() -> str:
    header = struct.pack('>IIBBBBB', 256, 256, 8, 2, 0, 0, 0)
    pixels = (b'\x00' + b'\xff\x00\x00' * 256) * 256
    image = b'\x89PNG\r\n\x1a\n'
    image += png_chunk(b'IHDR', header)
    image += png_chunk(b'IDAT', zlib.compress(pixels))
    image += png_chunk(b'IEND', b'')
    return base64.b64encode(image).decode('ascii')


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    example = Path(__file__).resolve().parent
    commit = subprocess.check_output(
        ['git', '-C', str(example), 'rev-parse', 'HEAD'], text=True,
    ).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = args.output / 'dataset'
    payload.mkdir()
    image = red_image()
    question = 'What color fills this image? Answer with one color word.'
    record = {
        'images': [image],
        'prompt': [{'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': question},
        ]}],
        'completion': [{'role': 'assistant', 'content': [{'type': 'text', 'text': 'red'}]}],
    }
    (payload / 'records.jsonl').write_text(
        (json.dumps(record, allow_nan=False) + '\n') * 8, encoding='utf-8',
    )
    write_json(args.output / 'dataset.json', {
        'schema': 'envloop.dataset/v1',
        'dataset': {'name': 'envloop/cookbook-qwen4-mm', 'version': uuid4().hex,
                    'type': 'record', 'format': 'jsonl'},
        'splits': {'train': {'path': 'records.jsonl'}},
        'publication': {'private': True},
        'source': {'provider': 'github',
                   'repository': 'https://github.com/EnvLoop/envloop-cookbook',
                   'commit': commit},
    })
    settings = {'temperature': 0, 'max_tokens': 64,
                'chat_template_kwargs': {'enable_thinking': False}}
    write_json(args.output / 'image-chat.json', {
        **settings, 'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': question},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image}},
        ]}],
    })
    write_json(args.output / 'text-chat.json', {
        **settings, 'messages': [{'role': 'user', 'content': 'What is 17 + 25? Answer only the number.'}],
    })
    print(args.output)


if __name__ == '__main__':
    main()
