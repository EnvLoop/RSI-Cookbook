"""Select fork capabilities and Recipe tuning without modifying engine files."""
import importlib
import importlib.metadata
from pathlib import Path

from .errors import ExtensionError

_NAMES = {'split_qkv', 'lora_prompt_logprobs', 'glm_lora', 'deterministic_lora'}


def validate(names: object) -> list[str]:
    if (not isinstance(names, list) or any(not isinstance(name, str) or name not in _NAMES for name in names)
            or len(set(names)) != len(names)):
        raise ExtensionError('INFERENCE_EXTENSION_INVALID')
    return names


def _environment(names: object, directory: Path) -> dict[str, str]:
    """Require prebuilt engine capabilities and select explicit hardware tuning."""
    selected = validate(names)
    env = {'VLLM_PLUGINS': ''}
    capabilities = set(selected) - {'deterministic_lora'}
    if capabilities:
        if importlib.metadata.version('vllm').split('+')[0] != '0.33.0':
            raise ExtensionError('INFERENCE_EXTENSION_VERSION_UNSUPPORTED')
        runtime = importlib.import_module('vllm.envloop_runtime')
        if not capabilities <= runtime.CAPABILITIES:
            raise ExtensionError('INFERENCE_EXTENSION_LAYOUT_UNSUPPORTED')
    if 'deterministic_lora' in selected:
        if importlib.metadata.version('vllm').split('+')[0] != '0.33.0':
            raise ExtensionError('INFERENCE_EXTENSION_VERSION_UNSUPPORTED')
        folder = Path(__file__).parent / 'lora_configs'
        import torch
        try:
            names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        except (OSError, RuntimeError, AssertionError) as error:
            raise ExtensionError('INFERENCE_EXTENSION_DEVICE_UNKNOWN') from error
        # Match vLLM 0.31's load_lora_op_config, using visible CUDA ordinals.
        if not names or any(not (folder / (name.replace(' ', '_').replace('-', '_') + '_SHRINK.json')).is_file()
                            for name in names):
            raise ExtensionError('INFERENCE_EXTENSION_DEVICE_UNSUPPORTED')
        env['VLLM_TUNED_CONFIG_FOLDER'] = str(folder)
    return env


def environment(names: object, directory: Path) -> dict[str, str]:
    """Prepare explicit extensions, preserving only stable diagnostics for logs."""
    try:
        return _environment(names, directory)
    except ExtensionError:
        raise
    except (ValueError, OSError, ImportError, AttributeError) as error:
        raise ExtensionError('INFERENCE_EXTENSION_PREPARATION_FAILED') from error
