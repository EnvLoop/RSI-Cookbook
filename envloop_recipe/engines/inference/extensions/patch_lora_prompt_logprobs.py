"""Apply the backport of vLLM PR #62049 (lm_head LoRA rows for prompt logprobs) to the installed vLLM.

Upstream bug vllm-project/vllm#51594: ``LogitsProcessorWithLoRA`` applies the lm_head delta with the per-request
sampling mapping, but prompt logprobs compute logits for every prompt token, so a request's own lm_head adapter is
dropped from its prompt logprobs (it looked "ignored") and, in mixed batches, other requests' adapters leak in
(measured up to 15 nats on a pool replica, 2026-10-17). PR #62049 (open at the time of writing) maps those rows to
their batch tokens; ``vllm_patches/lora-prompt-logprobs-<version>.diff`` is its code, rebased onto the vLLM versions
we run (0.31.0 serving/pools, 0.26.0 training-head rollout). Drop this script once a vLLM release contains the fix.

Stdlib only (runs at replica setup inside the official image, which has no ``patch``/``git``). Idempotent; fails the
setup on any mismatch rather than serving wrong logprobs. ``VLLM_ROOT`` / ``VLLM_VERSION`` target another tree (tests).
"""
import os
import pathlib
import re
import sys

PATCHES = pathlib.Path(__file__).parent / "vllm_patches"


def hunks(diff: str) -> dict[str, list[tuple[str, str]]]:
    """(path, [(old_block, new_block), ...]) per file of a unified diff; hunk sizes come from the @@ headers."""
    files: dict[str, list[tuple[list[str], list[str]]]] = {}
    path: str | None = None
    old_left = new_left = 0
    current: tuple[list[str], list[str]] | None = None
    for line in diff.splitlines(keepends=True):
        if old_left or new_left:
            if current is None:
                raise ValueError('Invalid backport hunk')
            kind, text = (line[0], line[1:]) if line[:1] in (' ', '-', '+') else (' ', line)
            if kind in (' ', '-'):
                current[0].append(text)
                old_left -= 1
            if kind in (' ', '+'):
                current[1].append(text)
                new_left -= 1
        elif line.startswith('+++ '):
            path = line[4:].split('\t')[0].strip().removeprefix('b/')
            files[path] = []
        elif line.startswith('@@'):
            sizes = re.match(r'@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@', line)
            if sizes is None or path is None:
                raise ValueError('Invalid backport header')
            old_left, new_left = int(sizes.group(1) or 1), int(sizes.group(2) or 1)
            current = ([], [])
            files[path].append(current)
    if old_left or new_left:
        raise ValueError('Truncated backport')
    return {p: [(''.join(o), ''.join(n)) for o, n in hs] for p, hs in files.items()}


def apply(root: pathlib.Path, version: str) -> list[str]:
    diff = PATCHES / f"lora-prompt-logprobs-{version}.diff"
    if not diff.exists():
        raise ValueError(f"no lm_head prompt-logprob backport for vLLM {version}")
    changed = []
    for relative, file_hunks in hunks(diff.read_text()).items():
        target = root.parent / relative  # paths start with vllm/
        source = original = target.read_text()
        for old, new in file_hunks:
            if source.count(old) == 1:
                source = source.replace(old, new)
            elif source.count(new) != 1:  # neither unpatched nor already patched
                raise ValueError(f"backport does not match {relative}")
        if source != original:
            target.write_text(source)
            changed.append(relative)
    return changed


if __name__ == "__main__":
    if os.environ.get("VLLM_ROOT"):
        root, version = pathlib.Path(os.environ["VLLM_ROOT"]), os.environ["VLLM_VERSION"]
    else:
        import vllm

        root, version = pathlib.Path(vllm.__file__).parent, re.sub(r"\+.*$", "", vllm.__version__)
    changed = apply(root, version)
    print("LORA_PROMPT_LOGPROBS_PATCHED", version, ", ".join(changed) or "(already applied)")
    sys.exit(0)
