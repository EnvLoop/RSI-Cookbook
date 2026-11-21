# Finance Decision Preparation

Prepare finance decision data from the `default` configuration of
`EnvLoop/financial-decision-bench` on Hugging Face. The script resolves the source
revision to a commit and verifies shard checksums before selecting rows.

## Quick start

Requires Python 3.12+, `huggingface-hub`, and `pyarrow`.
Run from the repository root:

```bash
python -m envloop_cookbook.recipes.finance-decision-prepare.prepare \
  --round 1 --quick \
  --out-dir ./outputs/finance-quick \
  --cache-dir ./outputs/hf-cache \
  --dataset example/finance-decision@v1
```

This downloads source data and prepares 605 training rows. Remove `--quick` for
the full first-round selection.

## Outputs

- `request.json`: training request with inline records.
- `train_meta.json`: selected source rows for a later round.
- `val/records.jsonl` and `test/records.jsonl`: 275 held-out rows each.
- `focus.jsonl` and `calib.jsonl`: focused evaluation and calibration data.
- `dataset/manifest.json` and `dataset/files/`: record Dataset files, generated
  when `--dataset` is supplied.

Round two requires `--round 2`, `--previous PATH_TO_TRAIN_META`, and
`--parent-checkpoint envloop://model/NAMESPACE/NAME@VERSION`, without `--quick`.

## EnvLoop Recipe

These files are copied from
[envloop-recipe](https://github.com/EnvLoop/envloop-recipe/tree/main/envloop_recipe/recipes/finance/finance-decision-prepare).
`recipe.toml` and `entrypoint.sh` retain their upstream source paths and
`envloop_recipe` module names. The local command above prepares files only;
the upstream managed entrypoint also publishes the Dataset using platform-issued
Trial credentials.
