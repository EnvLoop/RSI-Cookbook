"""Use the prepared CUDA runtime and copy only this Recipe's Python closure."""
from __future__ import annotations

import importlib.metadata
import json
import re
import shutil
import sys
from pathlib import Path

from ..utils.fs import safe_path, safe_tree

RUNTIME = Path('/opt/envloop/runtime.json')


def prepared_python() -> Path:
    manifest = json.loads(safe_path(RUNTIME).read_text())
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
    return Path(sys.executable)


def provision(root: Path, private: Path, env: dict[str, str]) -> Path:
    python = prepared_python()
    library = private / 'library'
    package = library / 'envloop_recipe'
    package.mkdir(parents=True)
    shutil.copyfile(safe_path(root / 'envloop_recipe/__init__.py'), package / '__init__.py')
    shutil.copytree(safe_tree(root / 'envloop_recipe/engines'), package / 'engines',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    env['PYTHONPATH'] = str(library)
    (private / 'runtime-install.log').write_text('Using the verified preinstalled CUDA runtime\n')
    return python
