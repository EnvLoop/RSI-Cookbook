"""Translate bounded engine options into a loopback-only vLLM serve command."""
import json
import math
import re
from pathlib import PurePosixPath
from typing import Any

_FIELDS = {'model', 'revision', 'served_model_name', 'port', 'dtype', 'max_model_len',
           'tensor_parallel_size', 'data_parallel_size', 'lora_modules', 'max_lora_rank',
           'engine_args', 'chat_template', 'api_server_count'}
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
MAX_VLLM_IMAGES = 999


def _name(value: object) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value) or '..' in value:
        raise ValueError('Invalid engine name')
    return value


def _path(value: object) -> str:
    if (not isinstance(value, str) or not value.startswith('/')
            or PurePosixPath(value).as_posix() != value
            or any(not _NAME.fullmatch(part) or part in ('.', '..') for part in value.split('/')[1:])):
        raise ValueError('Engine input must be a canonical absolute local path')
    return value


def _integer(value: object, label: str, maximum: int | None = None) -> int:
    if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
        raise ValueError('Invalid engine ' + label)
    return value


def _compact_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def engine_command(config: dict[str, Any]) -> list[str]:
    """Construct vLLM argv from a closed schema, never shell text or user URLs.

    Remote models require a complete immutable Hub revision; local models are
    already verified by the platform. At most one materialized PEFT LoRA may be
    loaded at startup. Engine extensions are an explicit bounded allowlist.
    """
    required = {'model', 'served_model_name', 'port', 'dtype', 'max_model_len', 'tensor_parallel_size'}
    if not isinstance(config, dict) or not required <= config.keys() or config.keys() - _FIELDS:
        raise ValueError('Invalid engine configuration fields')
    model = config['model']
    if isinstance(model, str) and model.startswith('/'):
        _path(model)
    elif (not isinstance(model, str) or len(model.split('/')) != 2
          or any(not _NAME.fullmatch(part) or '..' in part for part in model.split('/'))):
        raise ValueError('Invalid engine model identity')
    revision = config.get('revision')
    if (revision is not None and (not isinstance(revision, str)
            or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', revision))):
        raise ValueError('Engine revision must be a complete immutable commit')
    if not model.startswith('/') and revision is None:
        raise ValueError('Remote model requires an immutable revision')
    served = _name(config['served_model_name'])
    if type(config['port']) is not int or not 1024 <= config['port'] <= 65535:
        raise ValueError('Engine port must be a platform-assigned unprivileged port')
    dtype = config['dtype']
    if dtype not in ('auto', 'half', 'float16', 'bfloat16', 'float', 'float32'):
        raise ValueError('Invalid engine dtype')
    context = _integer(config['max_model_len'], 'max_model_len')
    parallel = _integer(config['tensor_parallel_size'], 'tensor_parallel_size')
    argv = ['vllm', 'serve', model, '--host', '127.0.0.1', '--port', str(config['port']),
            '--served-model-name', served, '--dtype', dtype, '--max-model-len', str(context),
            '--tensor-parallel-size', str(parallel), '--load-format', 'safetensors']
    if 'data_parallel_size' in config:
        data_parallel = _integer(config['data_parallel_size'], 'data_parallel_size')
        argv += ['--data-parallel-size', str(data_parallel)]
    if 'api_server_count' in config:
        api_server_count = _integer(config['api_server_count'], 'api_server_count', maximum=4)
        argv += ['--api-server-count', str(api_server_count)]
    if revision is not None:
        argv += ['--revision', revision, '--tokenizer-revision', revision]
    modules = config.get('lora_modules', [])
    if not isinstance(modules, list) or len(modules) > 1:
        raise ValueError('Only one fixed LoRA input is supported')
    if modules:
        module = modules[0]
        if (not isinstance(module, dict) or not {'name', 'path'} <= module.keys()
                or module.keys() - {'name', 'path', 'base_model_name'}):
            raise ValueError('Invalid fixed LoRA input')
        name, path = _name(module['name']), _path(module['path'])
        rank = _integer(config.get('max_lora_rank'), 'max_lora_rank')
        if rank not in (8, 16, 32, 64, 128, 256, 320, 512):
            raise ValueError('Unsupported vLLM LoRA rank slot')
        spec = name + '=' + path
        if 'base_model_name' in module:
            spec = json.dumps({'name': name, 'path': path, 'base_model_name': _name(module['base_model_name'])})
        argv += ['--enable-lora', '--max-loras', '1', '--max-lora-rank', str(rank),
                 '--lora-modules', spec]
    elif 'max_lora_rank' in config:
        raise ValueError('max_lora_rank requires a LoRA input')
    if 'chat_template' in config:
        argv += ['--chat-template', _path(config['chat_template'])]
    extras = config.get('engine_args', {})
    booleans = {'enforce_eager', 'enable_prefix_caching', 'enable_chunked_prefill',
                'disable_log_requests', 'enable_auto_tool_choice', 'async_scheduling', 'language_model_only',
                'trust_remote_code'}
    integers = {'max_num_seqs', 'max_num_batched_tokens', 'seed', 'max_logprobs', 'kv_cache_memory_bytes'}
    enums = {'quantization': {'awq', 'gptq', 'fp8', 'fp8_per_tensor', 'fp8_per_block', 'online', 'compressed-tensors', 'bitsandbytes'},
             'kv_cache_dtype': {'auto', 'fp8', 'fp8_e4m3', 'fp8_e5m2'},
             'generation_config': {'vllm'},
             'logprobs_mode': {'raw_logprobs'},
             'reasoning_parser': {'qwen3', 'qwen4', 'deepseek_r1', 'glm45', 'none'},
             'tool_call_parser': {'qwen3_coder', 'qwen4', 'glm45', 'glm47', 'hermes'},
             'tokenizer_mode': {'auto', 'qwen4'},
             'gdn_prefill_backend': {'auto', 'triton', 'flashinfer', 'fla'},
             'linear_backend': {'auto', 'cutlass', 'deep_gemm', 'flashinfer'},
             'moe_backend': {'auto', 'triton', 'deep_gemm', 'flashinfer_cutlass', 'flashinfer', 'cutlass'}}
    fixed = {'gpu_memory_utilization', 'speculative_config', 'image_per_prompt', 'engram_config',
             'attention_config', 'compilation_config'}
    if not isinstance(extras, dict) or extras.keys() - (booleans | integers | enums.keys() | fixed):
        raise ValueError('Unsupported engine_args')
    for key, value in sorted(extras.items()):
        flag = '--' + key.replace('_', '-')
        if key in booleans:
            if type(value) is not bool:
                raise ValueError('Invalid boolean engine argument')
            # vLLM 0.31.0 uses argparse.BooleanOptionalAction, not disable-* aliases.
            option = 'enable_log_requests' if key == 'disable_log_requests' else key
            enabled = not value if key == 'disable_log_requests' else value
            argv += ['--' + ('' if enabled else 'no-') + option.replace('_', '-')]
        elif key in integers:
            if key == 'seed':
                if type(value) is not int or not 0 <= value <= 2**32 - 1:
                    raise ValueError('Invalid engine seed')
            else:
                _integer(value, key)
            argv += [flag, str(value)]
        elif key == 'image_per_prompt':
            count = _integer(value, key, maximum=MAX_VLLM_IMAGES)
            limits = {'video': 0} if count == MAX_VLLM_IMAGES else {'image': count, 'video': 0}
            argv += ['--limit-mm-per-prompt', _compact_json(limits),
                     '--mm-processor-kwargs', '{"size":{"shortest_edge":65536,"longest_edge":1048576}}']
        elif key == 'engram_config':
            if (not isinstance(value, dict) or set(value) != {'cpu_offload'}
                    or type(value['cpu_offload']) is not bool):
                raise ValueError('Only explicit Engram CPU offload is supported')
            argv += [flag, _compact_json(value)]
        elif key == 'speculative_config':
            if (not isinstance(value, dict) or not {'method', 'num_speculative_tokens'} <= value.keys()
                    or value.keys() - {'method', 'num_speculative_tokens', 'index_share_for_mtp_iteration'}
                    or value['method'] != 'mtp'):
                raise ValueError('Only fixed-model MTP speculation is supported')
            _integer(value['num_speculative_tokens'], 'num_speculative_tokens', maximum=16)
            if ('index_share_for_mtp_iteration' in value
                    and type(value['index_share_for_mtp_iteration']) is not bool):
                raise ValueError('Invalid index_share_for_mtp_iteration')
            argv += [flag, _compact_json(value)]
        elif key == 'attention_config':
            if (not isinstance(value, dict) or not value
                    or value.keys() - {'indexer_kv_dtype'}
                    or value.get('indexer_kv_dtype') not in ('auto', 'fp8', 'fp8_e4m3', 'fp8_e5m2')):
                raise ValueError('Only indexer_kv_dtype attention config is supported')
            argv += [flag, _compact_json(value)]
        elif key == 'compilation_config':
            if (not isinstance(value, dict) or not value
                    or value.keys() - {'mode', 'cudagraph_mode'}):
                raise ValueError('Only mode and cudagraph_mode compilation config are supported')
            if 'mode' in value and (type(value['mode']) is not int or not 0 <= value['mode'] <= 3):
                raise ValueError('Invalid compilation mode')
            if ('cudagraph_mode' in value and value['cudagraph_mode'] not in
                    ('NONE', 'FULL_DECODE_ONLY', 'FULL_AND_PIECEWISE', 'PIECEWISE')):
                raise ValueError('Invalid cudagraph_mode')
            argv += [flag, _compact_json(value)]
        elif key == 'gpu_memory_utilization':
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError('Invalid engine GPU memory utilization')
            argv += [flag, str(value)]
        elif not isinstance(value, str) or value not in enums[key]:
            raise ValueError('Invalid enumerated engine argument')
        else:
            argv += [flag, value]
    return argv
