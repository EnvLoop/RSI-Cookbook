"""Generate synthetic Qwen4 inputs locally without contacting EnvLoop."""

import argparse
import base64
import json
import struct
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
    parser.add_argument('--plan', action='store_true', help='Print offline multimodal workflow summary without writing files')
    parser.add_argument('--output', type=Path, help='New output directory')
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({
            'task': 'envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm',
            'model': 'Qwen/Qwen4-35B-A3B',
            'train_recipe': 'envloop/train-qwen4-35b-a3b-lora-sft-swift',
            'inference_recipe': 'envloop/inference-qwen4-35b-a3b-vllm',
            'records': 8,
            'image_shape': [256, 256],
        }, indent=2))
        return
    if args.output is None:
        parser.error('--output is required unless --plan is set')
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
    })
    print(args.output)


if __name__ == '__main__':
    main()
