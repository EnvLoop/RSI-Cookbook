"""Use the prepared CUDA runtime and copy only this Recipe's Python closure."""
from __future__ import annotations

import importlib.metadata
import json
import re
import shutil
import sys
from pathlib import Path

from ..utils.fs import safe_path, safe_tree

RUNTIME = Path('/envloop/runtime/runtime.json')
LEGACY_RUNTIME = Path('/opt/envloop/runtime.json')
INFERENCE_RUNTIME = Path('/envloop/runtime/vllm-build/provenance.json')
SWIFT_RUNTIME = Path('/envloop/runtime/swift-runtime.json')


def prepared_inference_python() -> Path:
    try:
        runtime = safe_path(INFERENCE_RUNTIME)
    except FileNotFoundError:
        return prepared_python()
    manifest = json.loads(runtime.read_text())
    if (manifest.get('schema_version') != 'envloop.vllm-inference-base/v1'
            or not re.fullmatch(r'[0-9a-f]{40}', manifest.get('vllm_commit', ''))):
        raise ValueError('The prepared EnvLoop inference runtime is required')
    packages = manifest['packages']
    required = {'torch', 'transformers', 'vllm', 'flashinfer-python'}
    if not required <= packages.keys():
        raise ValueError('The prepared inference runtime is incomplete')
    for name in required:
        if importlib.metadata.version(name) != packages[name]:
            raise ValueError('The prepared inference runtime dependency changed: ' + name)
    if manifest.get('precompiled_version') != packages['vllm']:
        raise ValueError('The prepared inference native version changed')
    return Path(sys.executable)


def prepared_python(*, trainer: str = 'trl') -> Path:
    if trainer == 'swift' and SWIFT_RUNTIME.exists():
        runtime = safe_path(SWIFT_RUNTIME)
        manifest = json.loads(runtime.read_text())
        if (manifest.get('schema_version') != 'envloop.swift-runtime/v1'
                or not re.fullmatch(r'[0-9a-f]{40}', manifest.get('swift_commit', ''))):
            raise ValueError('The prepared EnvLoop Swift runtime is required')
        packages = manifest['packages']
        required = {'ms-swift', 'trl', 'torch', 'transformers', 'peft', 'datasets', 'accelerate'}
        if not required <= packages.keys():
            raise ValueError('The prepared Swift runtime is incomplete')
        python = runtime.parent / 'swift/bin/python'
        if not python.is_file() or Path(sys.executable).resolve() != python.resolve():
            raise ValueError('Swift launcher must use the prepared Swift interpreter')
        for name in required:
            if importlib.metadata.version(name) != packages[name]:
                raise ValueError('The prepared Swift runtime dependency changed: ' + name)
        return python
    # Only absence selects an already-pinned historical image; invalid canonical
    # files (including links), drift and unreadable manifests must fail closed.
    try:
        runtime = safe_path(RUNTIME)
    except FileNotFoundError:
        runtime = safe_path(LEGACY_RUNTIME)
    manifest = json.loads(runtime.read_text())
    if (manifest.get('schema_version') != 'envloop.cuda-runtime/v1'
            or not re.fullmatch(r'[0-9a-f]{40}', manifest.get('vllm_commit', ''))):
        raise ValueError('The prepared EnvLoop CUDA runtime is required')
    packages = manifest['packages']
    required = {'trl', 'torch', 'transformers', 'peft', 'datasets', 'accelerate', 'vllm'}
    if not required <= packages.keys():
        raise ValueError('The prepared CUDA runtime is incomplete')
    for name in required:
        if importlib.metadata.version(name) != packages[name]:
            raise ValueError('The prepared CUDA runtime dependency changed: ' + name)
    if trainer == 'swift':
        python = runtime.parent / 'swift/bin/python'
        if not python.is_file():
            raise ValueError('Swift requires the selected unified image runtime to include Swift')
        return python
    return Path(sys.executable)


def provision(root: Path, private: Path, env: dict[str, str], *, trainer: str = 'trl') -> Path:
    python = prepared_python(trainer=trainer) if trainer == 'swift' else prepared_python()
    library = private / 'library'
    package = library / 'envloop_recipe'
    package.mkdir(parents=True)
    shutil.copyfile(safe_path(root / 'envloop_recipe/__init__.py'), package / '__init__.py')
    shutil.copytree(safe_tree(root / 'envloop_recipe/engines'), package / 'engines',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    env['PYTHONPATH'] = str(library)
    (private / 'runtime-install.log').write_text(f'Using the prepared {trainer} CUDA runtime\n')
    return python
