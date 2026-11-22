"""Project vLLM counters into the generic, label-free Recipe metrics interface."""
import math
import re

_NAMES = {
    'vllm:num_requests_running': 'envloop_requests_running',
    'vllm:num_requests_waiting': 'envloop_requests_waiting',
    'vllm:prompt_tokens_total': 'envloop_prompt_tokens_total',
    'vllm:generation_tokens_total': 'envloop_generation_tokens_total',
    'vllm:request_success_total': 'envloop_requests_total',
}
_SAMPLE = re.compile(r'^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+(\S+)(?:\s+\S+)?$')


def prometheus(text: str) -> bytes:
    values: dict[str, float] = {}
    overflow: set[str] = set()
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line.strip())
        if match is None or match[1] not in _NAMES or match[1] in overflow:
            continue
        try:
            value = float(match[2])
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            total = values.get(match[1], 0.0) + value
            if math.isfinite(total):
                values[match[1]] = total
            else:
                values.pop(match[1], None)
                overflow.add(match[1])
    return ''.join(f'{target} {values[source]:.12g}\n' for source, target in _NAMES.items()
                   if source in values).encode()
