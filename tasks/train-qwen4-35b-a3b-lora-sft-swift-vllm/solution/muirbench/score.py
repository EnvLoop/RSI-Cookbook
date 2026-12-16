"""Score MuirBench predictions and compare a candidate against a baseline.

Predictions are JSONL rows ``{"id": ..., "text": "<model reply>"}`` (a row may
carry ``"error"`` instead; it counts as wrong). Labels are JSONL rows from
``prepare.py`` (``id``, ``answer``, ``task``, ``group``, ``n_options``).

  score.py --labels L --predictions P [--out metrics.json]
  score.py --labels L --baseline B --candidate C [--out compare.json]

The compare mode reports absolute percentage points and relative gain side by
side; relative gain is reported as null when the baseline accuracy is 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core


def load_predictions(path: str, labels: dict[str, dict[str, Any]]) -> dict[str, str | None]:
    preds: dict[str, str | None] = {}
    for row in core.read_jsonl(path):
        item_index = str(row['id'])
        if item_index not in labels:
            raise ValueError(f'prediction for unknown id {item_index}')
        if item_index in preds:
            raise ValueError(f'duplicate prediction for id {item_index}')
        preds[item_index] = None if row.get('error') else core.extract_choice(row.get('text'), labels[item_index]['n_options'])
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--predictions')
    ap.add_argument('--baseline')
    ap.add_argument('--candidate')
    ap.add_argument('--out')
    ap.add_argument('--bootstrap-iters', type=int, default=10000)
    arguments = ap.parse_args()
    labels = {str(record['id']): record for record in core.read_jsonl(arguments.labels)}
    if arguments.predictions and not (arguments.baseline or arguments.candidate):
        split_value = core.score_predictions(load_predictions(arguments.predictions, labels), labels)
        split_value.pop('per_item')
        result: dict[str, Any] = split_value
    elif arguments.baseline and arguments.candidate and not arguments.predictions:
        sb = core.score_predictions(load_predictions(arguments.baseline, labels), labels)
        sc = core.score_predictions(load_predictions(arguments.candidate, labels), labels)
        groups = {item_index: label_value['group'] for item_index, label_value in labels.items()}
        result = {
            'baseline': {field_name: field_value for field_name, field_value in sb.items() if field_name != 'per_item'},
            'candidate': {field_name: field_value for field_name, field_value in sc.items() if field_name != 'per_item'},
            'lift': core.lift(sb['accuracy'], sc['accuracy']),
            'bootstrap': core.paired_bootstrap(sb['per_item'], sc['per_item'], groups, arguments.bootstrap_iters),
        }
    else:
        ap.error('use --predictions, or --baseline together with --candidate')
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if arguments.out:
        Path(arguments.out).write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
