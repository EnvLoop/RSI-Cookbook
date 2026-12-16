"""Pure-stdlib helpers for the MuirBench multi-image adapter evaluation.

Everything here is deterministic and offline: grouping, split selection,
prompt construction, answer extraction, scoring and paired statistics. Heavy
dependencies (pyarrow, PIL) are only imported by ``prepare.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Sequence

HF_REPO = 'MUIRBENCH/MUIRBENCH'
HF_REVISION = '4c393cffc985c77d28de3b9045e2e5186920df80'
HF_LICENSE = 'cc-by-4.0'
LETTERS = 'ABCDE'
IMAGE_TOKEN = '<image>'
SPLITS = ('train', 'dev', 'test')
SYSTEM_HINT = ('Answer the multiple-choice question about the images. '
               'Reply with only the letter of the correct option.')



MAX_GROUP_ITEMS = 10


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, element: str) -> None:
        self.parent.setdefault(element, element)

    def find(self, element: str) -> str:
        while self.parent[element] != element:
            self.parent[element] = self.parent[self.parent[element]]
            element = self.parent[element]
        return element

    def union(self, arguments: str, second_value: str) -> None:
        ra, rb = self.find(arguments), self.find(second_value)
        if ra != rb:

            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def build_groups(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Map item idx -> group id. Items sharing any image sha256 or linked by
    ``counterpart_idx`` end up in one group, so no image leaks across splits."""
    uf = _UnionFind()
    for it in items:
        uf.add(it['idx'])
    known = {it['idx'] for it in items}
    first_owner: dict[str, str] = {}
    for it in items:
        cp = it.get('counterpart_idx')
        if cp and cp in known:
            uf.union(it['idx'], cp)
        for height in it['image_sha256']:
            if height in first_owner:
                uf.union(it['idx'], first_owner[height])
            else:
                first_owner[height] = it['idx']
    return {it['idx']: 'g' + uf.find(it['idx']) for it in items}


def _rank(seed: str, key: str) -> str:
    return hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()


def select_splits(items: Sequence[dict[str, Any]], groups: dict[str, str],
                  sizes: dict[str, int], seed: str,
                  max_group_items: int = MAX_GROUP_ITEMS) -> dict[str, list[str]]:
    """Deterministic task-stratified, group-atomic selection of idx per split.

    Splits are filled in the order test, dev, train. A group is accepted into a
    split only if it keeps every task within its (rounded-up) proportional quota
    and the split under its size; groups larger than ``max_group_items`` are
    excluded from all splits."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_group[groups[it['idx']]].append(it)
    eligible = {group_map: field_value for group_map, field_value in by_group.items() if len(field_value) <= max_group_items}
    task_share = Counter(it['task'] for field_value in eligible.values() for it in field_value)
    total = sum(task_share.values())
    order = sorted(eligible, key=lambda group_map: _rank(seed, group_map))
    used: set[str] = set()
    out: dict[str, list[str]] = {}
    for split in ('test', 'dev', 'train'):
        target = sizes[split]
        quota = {text_value: max(2, math.ceil(target * item_count / total)) for text_value, item_count in task_share.items()}
        taken: Counter[str] = Counter()
        chosen: list[str] = []
        for group_map in order:
            if group_map in used or len(chosen) >= target:
                continue
            members = eligible[group_map]
            if len(chosen) + len(members) > target:
                continue
            need = Counter(match_value['task'] for match_value in members)
            if any(taken[text_value] + candidate_value > quota[text_value] for text_value, candidate_value in need.items()):
                continue
            used.add(group_map)
            taken.update(need)
            chosen.extend(match_value['idx'] for match_value in members)
        out[split] = sorted(chosen, key=lambda element: (len(element), element))
    return out


def split_of(selection: dict[str, list[str]]) -> dict[str, str]:
    return {idx: split_value for split_value, ids in selection.items() for idx in ids}


def assert_no_leakage(items: Sequence[dict[str, Any]], groups: dict[str, str],
                      selection: dict[str, list[str]]) -> dict[str, int]:
    """Raise if a group or an image hash occurs in more than one split."""
    where = split_of(selection)
    by_idx = {it['idx']: it for it in items}
    group_split: dict[str, str] = {}
    image_split: dict[str, str] = {}
    for idx, split_value in where.items():
        group_map = groups[idx]
        if group_split.setdefault(group_map, split_value) != split_value:
            raise AssertionError(f'group {group_map} spans splits')
        for height in by_idx[idx]['image_sha256']:
            if image_split.setdefault(height, split_value) != split_value:
                raise AssertionError(f'image {height[:12]} spans splits')
    overlap = sum(len(set(selection[arguments]) & set(selection[second_value]))
                  for arguments, second_value in (('train', 'dev'), ('train', 'test'), ('dev', 'test')))
    if overlap:
        raise AssertionError('item overlap between splits')
    return {'groups': len(group_split), 'images': len(image_split)}




def interleave(item: dict[str, Any], image_block: Callable[[int], dict[str, Any]]
               ) -> list[dict[str, Any]]:
    """Content blocks with each ``<image>`` placeholder replaced in order.

    Returns blocks of {'type': 'text'} and whatever ``image_block(i)`` yields.
    Any images not covered by a placeholder are prepended (never dropped), and
    surplus placeholders are rendered as plain text."""
    item_count = len(item['image_sha256'])
    letters = LETTERS[:len(item['options'])]
    text = item['question'].rstrip() + '\n' + '\n'.join(
        f'{letters[item_index]}. {option_value}' for item_index, option_value in enumerate(item['options']))
    parts = text.split(IMAGE_TOKEN)
    placeholders = len(parts) - 1
    blocks: list[dict[str, Any]] = []
    used = min(placeholders, item_count)
    for item_index in range(item_count - used):
        blocks.append(image_block(item_index))
    nxt = item_count - used
    for field_name, part in enumerate(parts):
        if part:
            blocks.append({'type': 'text', 'text': part})
        if field_name < placeholders:
            if nxt < item_count:
                blocks.append(image_block(nxt))
                nxt += 1
            else:
                blocks.append({'type': 'text', 'text': IMAGE_TOKEN})
    blocks.append({'type': 'text', 'text': '\n' + SYSTEM_HINT})
    return merge_adjacent_text(blocks)


def merge_adjacent_text(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for second_value in blocks:
        if out and second_value['type'] == 'text' and out[-1]['type'] == 'text':
            out[-1] = {'type': 'text', 'text': out[-1]['text'] + second_value['text']}
        else:
            out.append(second_value)
    return out


def sft_record(item: dict[str, Any], images_b64: Sequence[str]) -> dict[str, Any]:
    return {
        'images': list(images_b64),
        'prompt': [{'role': 'user', 'content': interleave(item, lambda item_index: {'type': 'image'})}],
        'completion': [{'role': 'assistant',
                        'content': [{'type': 'text', 'text': item['answer']}]}],
    }


def eval_request(item: dict[str, Any], images_data_uri: Sequence[str]) -> dict[str, Any]:
    """OpenAI-style chat body, identical for baseline and adapter runs."""
    return {
        'temperature': 0,
        'max_tokens': 16,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'user', 'content': interleave(
            item, lambda item_index: {'type': 'image_url', 'image_url': {'url': images_data_uri[item_index]}})}],
    }




_ANSWER_RE = re.compile(r'(?<![A-Za-z0-9])\(?([A-E])\)?(?![A-Za-z0-9])')


def extract_choice(text: str | None, n_options: int) -> str | None:
    """First standalone option letter within the allowed range, else None.

    Matches 'C', '(C)', 'C.', 'Answer: C'. Lowercase prose such as 'a cat' is
    deliberately not matched (letters must be uppercase)."""
    if not text:
        return None
    allowed = LETTERS[:n_options]
    for match_value in _ANSWER_RE.finditer(text.strip()):
        if match_value.group(1) in allowed:
            return match_value.group(1)
    return None


def score_predictions(preds: dict[str, str | None], labels: dict[str, dict[str, Any]]
                      ) -> dict[str, Any]:
    """Accuracy over *all* labelled items; a missing/invalid prediction is wrong."""
    correct = {item_index: int(preds.get(item_index) == label_value['answer']) for item_index, label_value in labels.items()}
    item_count = len(labels)
    invalid = sum(1 for item_index in labels if preds.get(item_index) is None)
    per_task: dict[str, list[int]] = defaultdict(list)
    for item_index, label_value in labels.items():
        per_task[label_value['task']].append(correct[item_index])
    return {
        'n': item_count,
        'correct': sum(correct.values()),
        'accuracy': sum(correct.values()) / item_count if item_count else None,
        'invalid': invalid,
        'per_task': {text_value: {'n': len(field_value), 'accuracy': sum(field_value) / len(field_value)} for text_value, field_value in sorted(per_task.items())},
        'per_item': correct,
    }


def lift(baseline: float, candidate: float) -> dict[str, Any]:
    """Absolute percentage points and relative gain; relative is undefined at 0."""
    out: dict[str, Any] = {'baseline': baseline, 'candidate': candidate,
                           'absolute_pp': (candidate - baseline) * 100}
    if baseline > 0:
        out['relative'] = (candidate - baseline) / baseline
        out['relative_defined'] = True
    else:
        out['relative'] = None
        out['relative_defined'] = False
        out['note'] = 'baseline accuracy is 0: relative gain is undefined and must not be claimed'
    return out


def paired_bootstrap(base_correct: dict[str, int], cand_correct: dict[str, int],
                     groups: dict[str, str], iters: int = 10000, seed: int = 0
                     ) -> dict[str, Any]:
    """Cluster bootstrap (by group) of the candidate-minus-baseline accuracy
    difference and, when the baseline mean is positive, of the relative gain."""
    ids = sorted(base_correct)
    if set(ids) != set(cand_correct):
        raise ValueError('baseline and candidate cover different items')
    clusters: dict[str, list[str]] = defaultdict(list)
    for item_index in ids:
        clusters[groups[item_index]].append(item_index)
    keys = sorted(clusters)
    rng = random.Random(seed)
    diffs: list[float] = []
    rels: list[float] = []
    for _ in range(iters):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        item_count = second_value = candidate_value = 0
        for field_name in pick:
            for item_index in clusters[field_name]:
                item_count += 1
                second_value += base_correct[item_index]
                candidate_value += cand_correct[item_index]
        diffs.append((candidate_value - second_value) / item_count)
        if second_value > 0:
            rels.append((candidate_value - second_value) / second_value)

    def ci(field_value: list[float]) -> list[float] | None:
        if not field_value:
            return None
        field_value = sorted(field_value)
        return [field_value[int(0.025 * (len(field_value) - 1))], field_value[int(0.975 * (len(field_value) - 1))]]

    n_all = len(ids)
    p_not_better = sum(1 for difference_value in diffs if difference_value <= 0) / iters
    return {'iters': iters, 'seed': seed, 'clusters': len(keys),
            'diff_ci95': ci(diffs), 'relative_ci95': ci(rels),
            'p_diff_le_0': p_not_better, 'n': n_all}




def percentiles(values: Sequence[float], qs: Iterable[float] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
                ) -> dict[str, float]:
    field_value = sorted(values)
    if not field_value:
        return {}
    return {f'p{int(question_value * 100)}': float(field_value[min(len(field_value) - 1, round(question_value * (len(field_value) - 1)))]) for question_value in qs}


QWEN4_FACTOR = 32
QWEN4_MIN_PIXELS = 65536
QWEN4_MAX_PIXELS = 16777216


def smart_resize(height: int, width: int, factor: int = QWEN4_FACTOR, min_pixels: int = QWEN4_MIN_PIXELS,
                 max_pixels: int = QWEN4_MAX_PIXELS) -> tuple[int, int]:
    """Qwen2-VL image processor resize rule (re-implemented, no remote code run)."""
    hb = max(factor, round(height / factor) * factor)
    wb = max(factor, round(width / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        hb = max(factor, math.floor(height / beta / factor) * factor)
        wb = max(factor, math.floor(width / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        hb = math.ceil(height * beta / factor) * factor
        wb = math.ceil(width * beta / factor) * factor
    return hb, wb


def image_token_count(width: int, height: int) -> int:
    """<|image_pad|> tokens: grid_thw.prod() // merge_size**2, plus start/end markers."""
    hb, wb = smart_resize(height, width)
    return (hb // 16) * (wb // 16) // 4 + 2


def estimate_tokens(item: dict[str, Any], image_size: Sequence[tuple[int, int]],
                    count_text: Callable[[str], int] | None = None) -> dict[str, int]:
    """Prompt-token estimate. Image tokens follow the pinned Qwen4 processor rule
    exactly; text tokens use ``count_text`` (e.g. the pinned tokenizer-compat
    tokenizer) or chars/4, plus a fixed 12-token chat-template allowance."""
    img = sum(image_token_count(width, height) for width, height in image_size)
    text = item['question'] + '\n' + '\n'.join(item['options']) + '\n' + SYSTEM_HINT
    txt = (count_text(text) if count_text else math.ceil(len(text) / 4)) + 12
    return {'image_tokens': img, 'text_tokens': txt, 'total': img + txt}


def distribution(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        'items': len(rows),
        'images_per_item': dict(sorted(Counter(record['n_images'] for record in rows).items())),
        'images_per_item_stats': percentiles([record['n_images'] for record in rows]),
        'est_prompt_tokens': percentiles([record['est_tokens']['total'] for record in rows]),
        'est_prompt_tokens_mean': (sum(record['est_tokens']['total'] for record in rows) / len(rows)) if rows else None,
        'tasks': dict(sorted(Counter(record['task'] for record in rows).items())),
        'answers': dict(sorted(Counter(record['answer'] for record in rows).items())),
    }


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as stream:
        for record in rows:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
