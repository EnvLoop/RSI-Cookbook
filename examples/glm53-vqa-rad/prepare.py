"""Prepare the frozen VQA-RAD subset with the official Recipe's CPU preflight."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

SOURCE_REVISION = '91b704a15a2738773c4b96f26a51d1cb54a2d3a4'
MODEL_REVISION = 'eb9eb208eb0d988989d07a6a12d0fdeb5f52574a'
DATA_REVISION = 'bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output directory')
    source = args.recipe_source.resolve()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', SOURCE_REVISION], text=True).strip()
    if commit != SOURCE_REVISION:
        raise ValueError('The fixed Recipe source commit is unavailable')
    os.umask(0o077)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = snapshot_download(repo_id='flaviagiammarino/vqa-rad', repo_type='dataset',
        revision=DATA_REVISION, cache_dir=str(args.cache_dir), allow_patterns=['data/*.parquet'])
    processor = snapshot_download(repo_id='zai-org/GLM-5.3-Flash', revision=MODEL_REVISION,
        cache_dir=str(args.cache_dir), allow_patterns=['*.json', '*.jinja', '*.model'],
        ignore_patterns=['model.safetensors.index.json'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='glm53-preparation-', dir=args.cache_dir) as temporary:
        closure = Path(temporary)
        paths = ['envloop_recipe/__init__.py', 'envloop_recipe/engines',
                 'envloop_recipe/recipes/train/glm53-flash-unsloth-sft']
        names = subprocess.check_output(['git', '-C', str(source), 'ls-tree', '-rz', '--name-only',
                                         SOURCE_REVISION, '--', *paths]).split(b'\0')
        for raw_name in names:
            if not raw_name:
                continue
            name = raw_name.decode()
            destination = closure / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(subprocess.check_output(['git', '-C', str(source), 'show', SOURCE_REVISION + ':' + name]))
        script = closure / 'envloop_recipe/recipes/train/glm53-flash-unsloth-sft/prepare_vqa_rad.py'
        subprocess.run([sys.executable, str(script), '--source', str(dataset), '--processor-dir', str(processor),
            '--output', str(args.output.resolve()), '--train-limit', '64', '--eval-limit', '16',
            '--seed', '42', '--max-length', '4096', '--max-new-tokens', '64'],
            env=dict(os.environ) | {'PYTHONPATH': str(closure)}, check=True)
    print(json.dumps({'prepared': str(args.output), 'recipe_source_commit': SOURCE_REVISION,
                      'dataset_revision': DATA_REVISION, 'model_revision': MODEL_REVISION}))


if __name__ == '__main__':
    main()
