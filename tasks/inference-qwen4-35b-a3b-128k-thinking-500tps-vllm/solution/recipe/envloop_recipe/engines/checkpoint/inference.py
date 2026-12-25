"""Check a delivered LoRA's base identity before handing its weights to vLLM."""
from pathlib import Path

from ..utils.json import read_json


def adapter_path(path: str, model: str, revision: str) -> Path:
    root = Path(path)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError('Adapter requires a materialized absolute directory')
    meta = read_json(root / 'adapter_config.json')
    if (not isinstance(meta, dict) or meta.get('peft_type') != 'LORA'
            or meta.get('task_type') != 'CAUSAL_LM'
            or meta.get('base_model_name_or_path') != model or meta.get('revision') != revision):
        raise ValueError('Adapter does not match the fixed inference model')
    return root
