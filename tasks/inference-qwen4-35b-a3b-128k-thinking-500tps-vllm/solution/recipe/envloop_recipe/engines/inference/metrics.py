"""Project observed engine metrics without model names or arbitrary labels."""
import math
import re

_NAMES = {
    'vllm:num_requests_running': 'envloop_requests_running',
    'vllm:num_requests_waiting': 'envloop_requests_waiting',
    'vllm:prompt_tokens_total': 'envloop_prompt_tokens_total',
    'vllm:generation_tokens_total': 'envloop_generation_tokens_total',
    'vllm:request_success_total': 'envloop_requests_total',
    'vllm:num_requests_swapped': 'envloop_num_requests_swapped',
    'vllm:kv_cache_usage_perc': 'envloop_kv_cache_usage_perc',
    'vllm:gpu_cache_usage_perc': 'envloop_kv_cache_usage_perc',
    'vllm:num_preemptions_total': 'envloop_num_preemptions_total',
    'vllm:prefix_cache_queries_total': 'envloop_prefix_cache_queries_total',
    'vllm:prefix_cache_hits_total': 'envloop_prefix_cache_hits_total',
}
_LATENCIES = (
    'time_to_first_token_seconds', 'inter_token_latency_seconds', 'time_per_output_token_seconds',
    'request_time_per_output_token_seconds', 'e2e_request_latency_seconds', 'request_queue_time_seconds',
    'request_prefill_time_seconds', 'request_decode_time_seconds', 'request_inference_time_seconds',
)
for _family in _LATENCIES:
    for _suffix in ('bucket', 'sum', 'count'):
        _NAMES[f'vllm:{_family}_{_suffix}'] = f'envloop_{_family}_{_suffix}'
_SAMPLE = re.compile(r'^(vllm:[a-z_]+)(\{(?:[^"{}]|"(?:[^"\\]|\\.)*")*\})?\s+(\S+)(?:\s+\S+)?$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def prometheus(text: str) -> bytes:
    values: dict[str, list[float]] = {}
    overflow: set[str] = set()
    if len(text) > 4 * 1024 * 1024:
        raise ValueError('Engine metrics too large')
    for line in text.splitlines()[:20000]:
        match = _SAMPLE.fullmatch(line.strip())
        if match is None or match[1] not in _NAMES:
            continue
        source, raw_labels, raw_value = match.groups()
        labels = dict(_LABEL.findall(raw_labels or ''))
        public_labels = []
        engine = labels.get('engine', '')
        if re.fullmatch(r'[0-9]{1,2}', engine) and int(engine) < 64:
            public_labels.append(f'engine="{int(engine)}"')
        try:
            value = float(raw_value)
            if source.endswith('_bucket'):
                bound = float(labels['le'])
                if math.isnan(bound) or bound < 0:
                    continue
                boundary = '+Inf' if math.isinf(bound) else f'{bound:.12g}'
                public_labels.append(f'le="{boundary}"')
        except (ValueError, KeyError):
            continue
        target = _NAMES[source] + ('{' + ','.join(public_labels) + '}' if public_labels else '')
        if target in overflow:
            continue
        if math.isfinite(value) and value >= 0:
            previous, count = values.get(target, [0.0, 0.0])
            total = previous + value
            if math.isfinite(total):
                values[target] = [total, count + 1]
            else:
                values.pop(target, None)
                overflow.add(target)
    if len(values) > 4096:
        raise ValueError('Too many engine metrics')
    return ''.join(f'{key} {total / count if key.startswith("envloop_kv_cache_usage_perc") else total:.12g}\n'
                   for key, (total, count) in values.items()).encode()
