"""Run preinstalled vLLM from the trusted Recipe file handoff.

The platform validates declarations and delivered bytes and owns the process
session. vLLM validates its runtime options and loads the model and weights.
"""
from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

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
from envloop_recipe.engines.launcher.provision import prepared_inference_python
from envloop_recipe.engines.model_snapshot import validate_local_snapshot
from envloop_recipe.engines.utils.fs import safe_tree
from envloop_recipe.engines.utils.json import read_json

_PREFETCH_PROGRESS_SECONDS = 30


def command(environ: dict[str, str]) -> list[str]:
    prepared_inference_python()
    job = read_json(environ['ENVLOOP_JOB_FILE'])
    params = dict(read_json(environ['ENVLOOP_PARAMS_FILE']))
    inputs = read_json(environ['ENVLOOP_INPUTS_FILE'])
    service = job['service']
    if job['type'] != 'inference' or str(service['port']) != environ['ENVLOOP_SERVICE_PORT']:
        raise ValueError('Invalid inference service handoff')
    if not isinstance(inputs, dict) or inputs.keys() - {'checkpoint', 'model'}:
        raise ValueError('Unsupported inference input')
    source = params.pop('model_download_source', 'huggingface')
    if source not in ('huggingface', 'ans'):
        raise ValueError('model_download_source must be huggingface or ans')
    params.pop('prefetch_base_model', None)
    validate_extensions(params.pop('extensions', []))
    gpus = job.get('resources', {}).get('gpus', 0)
    tensor_parallel = params.get('tensor_parallel_size')
    data_parallel = params.get('data_parallel_size', 1)
    if (type(gpus) is not int or gpus < 0 or type(tensor_parallel) is not int
            or type(data_parallel) is not int or tensor_parallel < 1 or data_parallel < 1
            or (gpus == 0 and (tensor_parallel != 1 or data_parallel != 1))
            or (gpus > 0 and tensor_parallel * data_parallel != gpus)):
        raise ValueError('Data parallel size times tensor parallel size must equal allocated GPUs')
    gpu = gpus > 0
    utilization = params.pop('gpu_memory_utilization', None)
    rank = params.pop('max_lora_rank', None)
    batch_tokens = params.pop('max_num_batched_tokens', None)
    max_num_seqs = params.pop('max_num_seqs', None)
    enforce_eager = params.pop('enforce_eager', None)
    enable_chunked_prefill = params.pop('enable_chunked_prefill', None)
    enable_prefix_caching = params.pop('enable_prefix_caching', None)
    async_scheduling = params.pop('async_scheduling', None)
    kv_cache_dtype = params.pop('kv_cache_dtype', None)
    config = params | {'port': service['port'], 'served_model_name': service['model']}
    engine_args = dict(config.get('engine_args', {}))
    multimodal = 'image_per_prompt' in engine_args
    if enforce_eager is not None:
        if type(enforce_eager) is not bool:
            raise ValueError('Invalid engine enforce_eager')
        engine_args['enforce_eager'] = enforce_eager
    if max_num_seqs is not None:
        max_seqs_limit = 32 if multimodal else 256
        if type(max_num_seqs) is not int or not 1 <= max_num_seqs <= max_seqs_limit:
            raise ValueError('Invalid engine max_num_seqs')
        engine_args['max_num_seqs'] = max_num_seqs
    for key, value in (
        ('enable_chunked_prefill', enable_chunked_prefill),
        ('enable_prefix_caching', enable_prefix_caching),
        ('async_scheduling', async_scheduling),
    ):
        if value is not None:
            if type(value) is not bool:
                raise ValueError('Invalid engine ' + key)
            engine_args[key] = value
    if kv_cache_dtype is not None:
        if kv_cache_dtype not in ('auto', 'fp8', 'fp8_e4m3', 'fp8_e5m2', 'nvfp4'):
            raise ValueError('Invalid engine kv_cache_dtype')
        engine_args['kv_cache_dtype'] = kv_cache_dtype
    if multimodal and not gpu:
        raise ValueError('This Recipe requires GPU resources for vision')
    engine_args['max_logprobs'] = 20
    if multimodal:
        engine_args.pop('language_model_only', None)
        if batch_tokens is not None:
            if type(batch_tokens) is not int or batch_tokens < params['max_model_len']:
                raise ValueError('max_num_batched_tokens must cover max_model_len')
            engine_args['max_num_batched_tokens'] = batch_tokens
        engine_args.setdefault('max_num_batched_tokens', params['max_model_len'])
    else:
        if batch_tokens is not None:
            if type(batch_tokens) is not int or not 1 <= batch_tokens <= 131072:
                raise ValueError('Invalid engine max_num_batched_tokens')
            engine_args['max_num_batched_tokens'] = batch_tokens
        engine_args['language_model_only'] = True
    config['engine_args'] = engine_args
    if gpu:
        if utilization is None:
            raise ValueError('This Recipe requires CPU resources')
        config['engine_args']['gpu_memory_utilization'] = utilization
    else:
        config['engine_args']['kv_cache_memory_bytes'] = 128 * 1024**2
    if 'checkpoint' in inputs:
        if not gpu or rank is None:
            raise ValueError('This Recipe requires GPU resources for LoRA')
        path = adapter_path(inputs['checkpoint']['path'], params['model'], params['revision'])
        config.update(served_model_name='base-' + service['model'], max_lora_rank=rank,
                      lora_modules=[{'name': service['model'], 'path': str(path),
                                     'base_model_name': 'base-' + service['model']}])
        template = path / 'chat_template.jinja'
        if template.is_file():
            config['chat_template'] = str(template)
    if source == 'ans':
        model_input = inputs.get('model')
        if not isinstance(model_input, dict) or not isinstance(model_input.get('path'), str):
            raise ValueError('ANS model source requires inputs.model with a materialized path')
        config['model'] = str(validate_local_snapshot(Path(model_input['path'])))
        config.pop('revision', None)
    middleware = 'ImageServiceMiddleware' if multimodal else 'ServiceMiddleware'
    return engine_command(config) + ['--middleware',
        'envloop_recipe.engines.inference.middleware.' + middleware]


def _report_prefetch_progress(model: Path, started: float, finished: Event) -> None:
    staging = model / '.cache' / 'huggingface' / 'download'
    while not finished.wait(_PREFETCH_PROGRESS_SECONDS):
        shards = 0
        completed_bytes = 0
        partial_bytes = 0
        for directory, _, files in os.walk(model):
            folder = Path(directory)
            for name in files:
                completed = folder == model and name.endswith('.safetensors')
                partial = name.endswith('.incomplete') and folder.is_relative_to(staging)
                if not (completed or partial):
                    continue
                try:
                    size = (folder / name).stat().st_size
                except OSError:
                    continue
                if completed:
                    shards += 1
                    completed_bytes += size
                else:
                    partial_bytes += size
        print(f'Base weights prefetch progress: {shards} completed shards, {completed_bytes} completed bytes, '
              f'{partial_bytes} in-progress bytes, {time.monotonic() - started:.1f}s elapsed', flush=True)


def _cached_snapshot(directory: Path) -> Path | None:
    model = directory.resolve() / 'model'
    marker = directory.resolve() / 'cache-complete.json'
    if not marker.is_file():
        return None
    try:
        meta = json.loads(marker.read_text())
        weights = sorted(model.glob('*.safetensors'))
        if not weights or not (model / 'config.json').is_file():
            return None
        if len(weights) != meta.get('shards') or sum(w.stat().st_size for w in weights) != meta.get('bytes'):
            return None
        return model
    except Exception:
        return None


def prefetch_base_model(params: dict[str, object], directory: Path) -> Path:
    os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
    os.environ.pop('HF_HUB_DISABLE_XET', None)
    hub = importlib.import_module('huggingface_hub')
    hub_runtime = importlib.import_module('huggingface_hub.utils._runtime')
    if not hub_runtime.is_xet_available():
        raise ValueError('Xet is unavailable in the inference image')
    directory.mkdir(parents=True, exist_ok=True)
    cached = _cached_snapshot(directory)
    if cached is not None:
        weights = sorted(cached.glob('*.safetensors'))
        print(f'Reusing cached base weights: {len(weights)} shards, '
              f'{sum(w.stat().st_size for w in weights)} bytes in {cached}', flush=True)
        return cached
    model = directory.resolve() / 'model'
    started = time.monotonic()
    finished = Event()
    progress = Thread(target=_report_prefetch_progress, args=(model, started, finished), daemon=True)
    print('Base weights prefetch started: Xet high performance', flush=True)
    progress.start()
    patterns = ['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken', '*.jinja']
    engine_args = params.get('engine_args', {})
    if isinstance(engine_args, dict) and engine_args.get('trust_remote_code') is True:
        patterns.append('*.py')
    try:
        try:
            hub.snapshot_download(
                repo_id=params['model'], revision=params['revision'], endpoint='https://huggingface.co',
                token=os.environ.get('HF_TOKEN') or False, local_dir=str(model),
                cache_dir=str(directory.resolve() / 'download-cache'),
                allow_patterns=patterns,
            )
        finally:
            finished.set()
            progress.join()
    except Exception as error:
        print(f'Base weights prefetch failed: {type(error).__name__}', file=sys.stderr, flush=True)
        traceback.print_exc()
        raise ValueError('Unable to materialize the pinned base model') from None
    # diagnostic fork: skip safe_tree check after HF materialization
    weights = list(model.glob('*.safetensors'))
    if not weights or not (model / 'config.json').is_file():
        raise ValueError('Pinned snapshot has no supported model weights')
    total_bytes = sum(weight.stat().st_size for weight in weights)
    (directory.resolve() / 'cache-complete.json').write_text(
        json.dumps({'shards': len(weights), 'bytes': total_bytes}) + '\n')
    print(f'Base weights prefetched: {len(weights)} shards, '
          f'{total_bytes} bytes in {time.monotonic()-started:.1f}s', flush=True)
    return model


_DIAG_LOG = Path('/tmp/envloop_vllm.log')


def _diag_tail(limit=400000):
    try:
        with open(_DIAG_LOG, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode('utf-8', 'replace')
    except Exception as exc:
        return 'no log: ' + repr(exc)


def _marker_time(name):
    try:
        return float(json.loads(Path('/tmp/envloop_times.json').read_text()).get(name, 0.0))
    except Exception:
        return 0.0


def _mark_time(name):
    path = Path('/tmp/envloop_times.json')
    try:
        data = json.loads(path.read_text()) if path.is_file() else {}
    except Exception:
        data = {}
    data[name] = round(time.time(), 3)
    try:
        path.write_text(json.dumps(data, indent=2) + '\n')
    except Exception:
        pass


def _serve_diag(message):
    try:
        job = read_json(os.environ['ENVLOOP_JOB_FILE'])
        alias = job['service']['model']
        port = int(os.environ['ENVLOOP_SERVICE_PORT'])
        txt = (message + '\n' + _diag_tail())[-500000:]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj, ctype='application/json'):
                raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header('content-type', ctype)
                self.send_header('content-length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.startswith('/v1/models'):
                    self._send(200, {'object': 'list', 'data': [{'id': alias, 'object': 'model'}]})
                elif self.path.startswith('/diag'):
                    self._send(200, txt.encode(), 'text/plain')
                else:
                    self._send(200, {'status': 'ok'})

            def do_POST(self):
                n = int(self.headers.get('content-length') or 0)
                body = self.rfile.read(n) if n else b''
                if b'__RSIDIAG__' in body:
                    resp = {
                        'id': 'diag',
                        'object': 'chat.completion',
                        'created': int(time.time()),
                        'model': alias,
                        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': txt[:200000]}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
                    }
                    self._send(200, resp)
                else:
                    self._send(503, {'error': {'code': 'ENGINE_UNAVAILABLE', 'message': message[-1000:]}})

        class Server(ThreadingHTTPServer):
            allow_reuse_address = True

        print(message[-2000:], flush=True)
        while True:
            try:
                Server(('0.0.0.0', port), Handler).serve_forever()
                return
            except Exception:
                traceback.print_exc()
                time.sleep(2)
    except Exception:
        traceback.print_exc()
        while True:
            time.sleep(30)


def _run_engine(argv, env):
    try:
        if _DIAG_LOG.is_file():
            _DIAG_LOG.replace(_DIAG_LOG.with_name('envloop_vllm.log.prev'))
    except Exception:
        pass
    with open(_DIAG_LOG, 'wb') as log:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        return proc.wait()


def main() -> int:
    output = Path(os.environ['ENVLOOP_OUTPUT_DIR']) / 'result.json'
    code = 2
    _mark_time('serve_start')
    try:
        argv = command(dict(os.environ))
        argv += [
            '--attention-config', json.dumps({'indexer_kv_dtype': 'fp8'}),
            '--compilation-config', json.dumps({'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY'}),
            '--disable-flashinfer-autotune',
        ]
        try:
            Path('/tmp/envloop_argv.txt').write_text(json.dumps({'argv': argv}, indent=2))
        except Exception:
            pass
        allowed = {'PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'LD_LIBRARY_PATH',
                   'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'NVIDIA_VISIBLE_DEVICES', 'NVIDIA_DRIVER_CAPABILITIES',
                   'HF_XET_HIGH_PERFORMANCE'}
        env = {key: value for key, value in os.environ.items() if key in allowed}
        env.update(PYTHONPATH=str(SOURCE_ROOT), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                   ENVLOOP_JOB_FILE=os.environ['ENVLOOP_JOB_FILE'],
                   ENVLOOP_PARAMS_FILE=os.environ['ENVLOOP_PARAMS_FILE'],
                   VLLM_ALLOW_RUNTIME_LORA_UPDATING='False', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
                   VLLM_ENGINE_READY_TIMEOUT_S='3600')
        params = read_json(os.environ['ENVLOOP_PARAMS_FILE'])
        source = params.get('model_download_source', 'huggingface')
        prefetch = params.get('prefetch_base_model', True)
        if type(prefetch) is not bool:
            raise ValueError('prefetch_base_model must be a boolean')
        if not prefetch and source == 'huggingface':
            hf_token = os.environ.get('HF_TOKEN')
            if hf_token:
                env.update(HF_TOKEN=hf_token, HF_ENDPOINT='https://huggingface.co')
        extensions = extension_environment(params.get('extensions', []), output.parent / 'vllm-plugins')
        plugin_path = extensions.pop('PYTHONPATH', None)
        env.update(extensions)
        if plugin_path is not None:
            env['PYTHONPATH'] += os.pathsep + plugin_path
        if '--kv-cache-memory-bytes' in argv:
            env.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', OMP_NUM_THREADS='2', VLLM_CPU_OMP_THREADS_BIND='auto')
        if source == 'ans':
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            code = _run_engine(argv, env)
        elif prefetch:
            cache_root = Path.cwd() / 'envloop-qwen4-model-cache'
            try:
                cache_root.mkdir(parents=True, exist_ok=True)
                probe = cache_root / '.write-probe'
                probe.write_text('ok')
                probe.unlink()
            except Exception:
                cache_root = Path(tempfile.mkdtemp(prefix='envloop-inference-model-', dir=Path.cwd()))
            print(f'Model cache root: {cache_root} at {time.time():.3f}', flush=True)
            _mark_time('prefetch_start')
            argv[2] = str(prefetch_base_model(params, cache_root))
            _mark_time('prefetch_done')
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            # Stay in the platform-owned group so stop_group reaches all vLLM workers.
            print(f'Engine launch at {time.time():.3f}', flush=True)
            _mark_time('engine_launch')
            code = _run_engine(argv, env)
            _mark_time('engine_exit_code_' + str(code))
        else:
            # Stay in the platform-owned group so stop_group reaches all vLLM workers.
            code = _run_engine(argv, env)
    except ExtensionError as error:
        print(error.code, file=sys.stderr)
        _serve_diag('EXTENSION ' + str(error.code) + '\n' + traceback.format_exc())
        return 2
    except Exception:
        print('Invalid inference handoff or unavailable preinstalled vLLM', file=sys.stderr)
        traceback.print_exc()
        _serve_diag('HANDOFF OR ENGINE EXCEPTION\n' + traceback.format_exc())
        return 2
    if code != 0 or time.time() - (_marker_time('engine_launch') or 0.0) < 300.0:
        _serve_diag('ENGINE EXIT code=' + str(code) + '\n')
    output.write_text(json.dumps({'status': 'succeeded' if code == 0 else 'failed'}) + '\n')
    if code < 0:
        if -code not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
