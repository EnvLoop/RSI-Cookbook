"""Version-bounded GLM fused projection registration in a private vLLM runtime."""
from pathlib import Path

_OLD = '''    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }'''
_NEW = '''    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "in_proj_qkvbfg_a": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"],
    }'''


def apply(root: Path, version: str) -> bool:
    if version != '0.31.0':
        raise ValueError('Unsupported vLLM version for glm_lora extension')
    path = root / 'models/glm5next/common/model.py'
    text = path.read_text()
    if _NEW in text:
        return False
    if text.count(_OLD) != 1:
        raise ValueError('Unexpected GLM packed module layout')
    path.write_text(text.replace(_OLD, _NEW))
    return True
