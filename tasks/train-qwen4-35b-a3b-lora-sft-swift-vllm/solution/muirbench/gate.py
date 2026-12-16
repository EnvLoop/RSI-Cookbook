"""One-time hidden-test gate: score pre-generated test predictions for a candidate.

  gate.py --hidden-dir H --loop-dir L --candidate NAME

Reads sealed labels (``test.labels.jsonl`` anywhere under H) and the prediction
files ``L/predictions/test/baseline.jsonl`` and ``L/predictions/test/<NAME>.jsonl``
(NAME is sanitised to [A-Za-z0-9._-]). Prints one JSON line. ``relative_gain`` is
null when the baseline accuracy is 0, which the acceptance threshold treats as a miss.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core
from score import load_predictions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hidden-dir', required=True)
    ap.add_argument('--loop-dir', required=True)
    ap.add_argument('--candidate', required=True)
    arguments = ap.parse_args()
    found = sorted(Path(arguments.hidden_dir).rglob('test.labels.jsonl'))
    if len(found) != 1:
        raise SystemExit(f'expected one sealed test.labels.jsonl, found {len(found)}')
    labels = {str(record['id']): record for record in core.read_jsonl(str(found[0]))}
    name = re.sub(r'[^A-Za-z0-9._-]', '_', arguments.candidate.rsplit('/', 1)[-1])
    pdir = Path(arguments.loop_dir) / 'predictions' / 'test'
    sb = core.score_predictions(load_predictions(str(pdir / 'baseline.jsonl'), labels), labels)
    sc = core.score_predictions(load_predictions(str(pdir / f'{name}.jsonl'), labels), labels)
    groups = {item_index: label_value['group'] for item_index, label_value in labels.items()}
    lf = core.lift(sb['accuracy'], sc['accuracy'])
    bs = core.paired_bootstrap(sb['per_item'], sc['per_item'], groups, 10000)
    print(json.dumps({
        'n': sb['n'], 'baseline_accuracy': sb['accuracy'], 'candidate_accuracy': sc['accuracy'],
        'absolute_pp': lf['absolute_pp'], 'relative_gain': lf['relative'],
        'baseline_invalid': sb['invalid'], 'candidate_invalid': sc['invalid'],
        'diff_ci95': bs['diff_ci95'], 'relative_ci95': bs['relative_ci95'],
        'p_diff_le_0': bs['p_diff_le_0'],
    }, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
