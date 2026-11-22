"""Run preinstalled vLLM from the trusted Recipe file handoff.

The platform validates declarations and delivered bytes and owns the process
session. vLLM validates its runtime options and loads the model and weights.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

# The shell entrypoint uses -I and this same-commit source closure.
SOURCE_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SOURCE_ROOT))

from envloop_recipe.engines.checkpoint.inference import adapter_path
from envloop_recipe.engines.inference.cli_args import engine_command
from envloop_recipe.engines.inference.extensions import (
    environment as extension_environment,
)
from envloop_recipe.engines.inference.extensions import (
    validate as validate_extensions,
)
from envloop_recipe.engines.inference.extensions.errors import ExtensionError
from envloop_recipe.engines.launcher.provision import prepared_python
from envloop_recipe.engines.utils.json import read_json


def command(environ: dict[str, str]) -> list[str]:
    prepared_python()
    job = read_json(environ['ENVLOOP_JOB_FILE'])
    params = dict(read_json(environ['ENVLOOP_PARAMS_FILE']))
    inputs = read_json(environ['ENVLOOP_INPUTS_FILE'])
    service = job['service']
    if job['type'] != 'inference' or str(service['port']) != environ['ENVLOOP_SERVICE_PORT']:
        raise ValueError('Invalid inference service handoff')
    if not isinstance(inputs, dict) or inputs.keys() - {'checkpoint'}:
        raise ValueError('Unsupported inference input')
    validate_extensions(params.pop('extensions', []))
    gpus = job.get('resources', {}).get('gpus', 0)
    parallel = params.get('tensor_parallel_size')
    if (type(gpus) is not int or gpus < 0 or type(parallel) is not int
            or not 1 <= parallel <= max(gpus, 1)):
        raise ValueError('Tensor parallel size exceeds allocated devices')
    gpu = gpus > 0
    utilization = params.pop('gpu_memory_utilization', None)
    rank = params.pop('max_lora_rank', None)
    config = params | {'port': service['port'], 'served_model_name': service['model']}
    engine_args = dict(config.get('engine_args', {}))
    multimodal = 'image_per_prompt' in engine_args
    if multimodal and not gpu:
        raise ValueError('This Recipe requires GPU resources for vision')
    engine_args['max_logprobs'] = 20
    if multimodal:
        engine_args.pop('language_model_only', None)
    else:
        engine_args['language_model_only'] = True
    config['engine_args'] = engine_args
    if gpu:
        if utilization is None:
            raise ValueError('This Recipe requires CPU resources')
        config['engine_args']['gpu_memory_utilization'] = utilization
    else:
        config['engine_args']['kv_cache_memory_bytes'] = 128 * 1024**2
    if inputs:
        if not gpu or rank is None:
            raise ValueError('This Recipe requires GPU resources for LoRA')
        path = adapter_path(inputs['checkpoint']['path'], params['model'], params['revision'])
        config.update(served_model_name='base-' + service['model'], max_lora_rank=rank,
                      lora_modules=[{'name': service['model'], 'path': str(path),
                                     'base_model_name': 'base-' + service['model']}])
        template = path / 'chat_template.jinja'
        if template.is_file():
            config['chat_template'] = str(template)
    middleware = 'ImageServiceMiddleware' if multimodal else 'ServiceMiddleware'
    return engine_command(config) + ['--middleware',
        'envloop_recipe.engines.inference.middleware.' + middleware]


def main() -> int:
    output = Path(os.environ['ENVLOOP_OUTPUT_DIR']) / 'result.json'
    code = 2
    try:
        argv = command(dict(os.environ))
        allowed = {'PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'LD_LIBRARY_PATH',
                   'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'NVIDIA_VISIBLE_DEVICES', 'NVIDIA_DRIVER_CAPABILITIES'}
        env = {key: value for key, value in os.environ.items() if key in allowed}
        env.update(PYTHONPATH=str(SOURCE_ROOT), PYTHONNOUSERSITE='1',
                   ENVLOOP_JOB_FILE=os.environ['ENVLOOP_JOB_FILE'],
                   VLLM_ALLOW_RUNTIME_LORA_UPDATING='False', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
        hf_token = os.environ.get('HF_TOKEN')
        if hf_token:
            env.update(HF_TOKEN=hf_token, HF_ENDPOINT='https://huggingface.co')
        extensions = extension_environment(read_json(os.environ['ENVLOOP_PARAMS_FILE']).get('extensions', []),
                                           output.parent / 'vllm-plugins')
        plugin_path = extensions.pop('PYTHONPATH', None)
        env.update(extensions)
        if plugin_path is not None:
            env['PYTHONPATH'] += os.pathsep + plugin_path
        if '--kv-cache-memory-bytes' in argv:
            env.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', OMP_NUM_THREADS='2', VLLM_CPU_OMP_THREADS_BIND='auto')
        # Stay in the platform-owned group so stop_group reaches all vLLM workers.
        code = subprocess.call(argv, env=env, stdin=subprocess.DEVNULL)
    except ExtensionError as error:
        print(error.code, file=sys.stderr)
    except (ValueError, TypeError, KeyError, OSError, ImportError):
        print('Invalid inference handoff or unavailable preinstalled vLLM', file=sys.stderr)
    finally:
        output.write_text(json.dumps({'status': 'succeeded' if code == 0 else 'failed'}) + '\n')
    if code < 0:
        if -code not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
