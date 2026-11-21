"""Prepare train, val (validation) and test splits from EnvLoop/financial-decision-bench.

Moved from the EnvHub `envloop/finance-decision-prepare` Runner script
(runners/finance-decision-prepare/prepare_data.py at EnvHub
80d0cd8448b45e8380c3ab8ae345a36bd67c41a7). The source selection functions remain
frozen in Recipe-local `_selection_v1`.
The selected 550 evaluation rows are deterministically partitioned into val and
test, 25 rows per ability each. Dataset output is declared in `prepare_settings.DATASET`.

Round 1 takes a balanced sample of all 11 abilities. Round 2 continues from the
round 1 Checkpoint, targets the --focus abilities (by default energy and
unit_and_parameter_mapping, the two weakest of the reference run), replays a few
rows of every other ability, and never reuses a round 1 base case.

    python -m envloop_recipe.recipes.finance.finance-decision-prepare.prepare --round 1 --quick --out-dir quick \
        --dataset envloop/finance-decision@VERSION

--quick keeps the first QUICK_ROWS_PER_ABILITY round 1 rows of each ability.

Each run writes into --out-dir:

    request.json      Train Job request with the rows inline (under 6 MiB); private
    train_meta.json   which source rows were used, for later rounds
    val/records.jsonl   275 validation rows: 25 per ability, for candidate selection
    test/records.jsonl  275 test rows: 25 per ability, for final evaluation
    focus.jsonl       150 more validation rows of each --focus ability
    calib.jsonl       1,100 more validation rows, 100 per ability

With --dataset NAMESPACE/NAME@VERSION it also writes a record Dataset for
`el dataset create`: dataset/files/{train,val,test}/records.jsonl and dataset/manifest.json,
whose source is the Hugging Face dataset pinned to its revision commit.

Only the `default` configuration is read. Its license and source terms are in
the dataset card; the noncommercial `crypto-nc` configuration is never mixed in.
Training rows come only from the upstream train split. Both val and test come
from disjoint base cases of the upstream validation split; they are local output
splits, not an upstream test split. A base case is the same question in three languages, so each
base case contributes one language, rotated, and never crosses into val or test.
calib.jsonl uses base cases outside val, test and focus.jsonl. Every
val, test, focus and calib row lists the option IDs of its question under `options`.
"""

import argparse
import collections
import hashlib
import json
import re
import uuid
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

from ._selection_v1 import (
    calib_set,
    encoded,
    eval_sets,
    quick,
    select,
)
from .prepare_settings import DATASET

REPO = "EnvLoop/financial-decision-bench"
COLUMNS = ["id", "base_case_id", "language", "ability", "messages", "answer"]
FOCUS = ["energy", "unit_and_parameter_mapping"]
REQUEST_LIMIT = 6 * 1024 * 1024
QUICK_HYPERPARAMS = {"epochs": 1, "batch_size": 8, "learning_rate": 3e-4}
# The settings of the reference run. Each round runs ceil(2 x rows / 16) steps.
TRAINING = {
    "base_model": "Qwen/Qwen3.5-4B",
    "recipe": "sft",
    "hyperparams": {
        "learning_rate": 2e-4,
        "epochs": 2,
        "lora_rank": 16,
        "batch_size": 16,
        "warmup_ratio": 0.05,
        "lr_scheduler": "cosine",
    },
    "max_length": 8192,
    "enable_thinking": False,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--previous", type=Path, help="Round 1 train_meta.json (round 2 only)"
    )
    parser.add_argument(
        "--parent-checkpoint",
        metavar="URI",
        help="envloop:// uri of the round 1 Checkpoint (round 2 only)",
    )
    parser.add_argument(
        "--focus",
        action="append",
        metavar="ABILITY",
        help=f"Ability for round 2 and focus.jsonl; repeat for more (default: {' '.join(FOCUS)})",
    )
    parser.add_argument(
        "--dataset",
        metavar="NAMESPACE/NAME@VERSION",
        help="Also write the rows as a record Dataset with this identity",
    )
    parser.add_argument(
        "--revision", default="v1.0.0", help="Dataset tag on Hugging Face"
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("hf-financial-decision-bench")
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Round 1 only: a short run of 55 rows per ability for one epoch",
    )
    args = parser.parse_args(argv)
    args.output_declaration = DATASET
    if args.dataset and not re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*@[0-9A-Za-z.+-]+", args.dataset
    ):
        parser.error("--dataset must look like NAMESPACE/NAME@VERSION")
    round2 = args.round == 2
    if round2 != bool(args.previous) or round2 != bool(args.parent_checkpoint):
        parser.error("--previous and --parent-checkpoint are required for round 2 only")
    if round2 and not args.parent_checkpoint.startswith("envloop://model/"):
        parser.error("--parent-checkpoint takes the Checkpoint uri, not its cp_ ID")
    if args.quick and round2:
        parser.error("--quick is for round 1 only")
    args.focus = sorted(set(args.focus or FOCUS))
    return args


def download(revision, cache_dir):
    """Fetch the default configuration and check it against SHA256SUMS."""
    commit = HfApi().dataset_info(REPO, revision=revision).sha
    root = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=commit,
            local_dir=cache_dir,
            allow_patterns=["data/default/*", "SHA256SUMS", "LICENSE"],
        )
    )
    expected = dict(
        line.split()[::-1] for line in (root / "SHA256SUMS").read_text().splitlines()
    )
    shards = sorted(root.glob("data/default/*/*.parquet"))
    if not shards:
        raise SystemExit("No default shards were downloaded")
    for shard in shards:
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        if expected.get(shard.relative_to(root).as_posix()) != digest:
            raise SystemExit(
                f"{shard} does not match SHA256SUMS; delete it and download again"
            )
    print(f"Verified {len(shards)} shards of {REPO}@{revision} ({commit})")
    return root, commit


def load(root, split):
    rows = []
    for shard in sorted(root.glob(f"data/default/*/{split}-*.parquet")):
        rows += pq.read_table(shard, columns=COLUMNS).to_pylist()
    # by_case[ability][base_case_id][language] -> row
    by_case = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in rows:
        by_case[row["ability"]][row["base_case_id"]][row["language"]] = row
    return by_case


def write_request(args, picked):
    """request.json for `el job submit --type train --spec`, with the rows inline."""
    path = args.out_dir / "request.json"
    # Keep the request_id of an earlier run of this script, so that resubmitting
    # the same rows returns the existing Job instead of starting a second one.
    request_id = (
        json.loads(path.read_text())["request_id"]
        if path.exists()
        else f"fin-decision-{'quick' if args.quick else f'r{args.round}'}-{uuid.uuid4().hex[:12]}"
    )
    request = {"request_id": request_id, **TRAINING}
    if args.quick:
        request["hyperparams"] = {**TRAINING["hyperparams"], **QUICK_HYPERPARAMS}
    if args.parent_checkpoint:
        request["parent_checkpoint"] = args.parent_checkpoint
    request["tags"] = {
        "experiment": "fin-decision",
        "round": "quick" if args.quick else str(args.round),
    }
    request["records"] = [record for _, record in picked]
    body = encoded(request)
    if len(encoded({"type": "train", **request})) > REQUEST_LIMIT:
        raise SystemExit("The request is over 6 MiB; publish the rows as a Dataset")
    path.write_bytes(body)
    return request


def write_dataset(args, picked, commit):
    """Record Dataset files and manifest for `el dataset create`."""
    declaration = args.output_declaration
    splits = declaration["splits"]
    path = args.out_dir / splits["train"]["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        for row, record in picked:
            # id, ability and language are kept for tracing; only messages are trained.
            fields = {"id": row["id"], "ability": row["ability"]}
            out.write(encoded({**fields, "language": row["language"], **record}))
            out.write(b"\n")
    files = []
    split_paths = {}
    for split, definition in splits.items():
        raw = (args.out_dir / definition["path"]).read_bytes()
        relative = f"{split}/records.jsonl"
        published = args.out_dir / "dataset" / "files" / relative
        published.parent.mkdir(parents=True, exist_ok=True)
        published.write_bytes(raw)
        split_paths[split] = relative
        files.append({"path": relative, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    namespace, rest = args.dataset.split("/", 1)
    name, version = rest.split("@", 1)
    manifest = {
        "schema": "envloop.dataset-records/v3",
        "dataset": {"namespace": namespace, "name": name, "version": version, "type": declaration["type"]},
        "config": declaration["config"],
        "splits": split_paths,
        "format": "jsonl",
        "files": files,
        # Where the rows come from: the Hugging Face dataset at its revision commit.
        "source": {
            "repository": f"https://huggingface.co/datasets/{REPO}",
            "commit": commit,
        },
    }
    manifest_path = args.out_dir / "dataset" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv=None):
    args = parse_args(argv)
    root, commit = download(args.revision, args.cache_dir)
    train, validation = load(root, "train"), load(root, "validation")
    abilities = sorted(train)
    unknown = set(args.focus) - set(abilities)
    if unknown:
        raise SystemExit(
            f"Unknown --focus {', '.join(sorted(unknown))}; choose from {', '.join(abilities)}"
        )
    main_eval, focus_eval = eval_sets(validation, abilities, args.focus)
    # Freeze the partition at preparation time, before publication or any tuning.
    # _selection_v1 emits 50 consecutive rows per ability; alternating rows keeps
    # both splits balanced and preserves every selected case and language.
    if collections.Counter(row["ability"] for row in main_eval) != dict.fromkeys(abilities, 50):
        raise SystemExit("Each ability requires 50 evaluation cases for val/test")
    val, test = main_eval[::2], main_eval[1::2]
    if len({row["base_case_id"] for row in main_eval}) != len(main_eval):
        raise SystemExit("val/test base case overlap")
    held_out = {row["base_case_id"] for row in main_eval + focus_eval}
    calib = calib_set(validation, abilities, held_out)
    held_out |= {row["base_case_id"] for row in calib}
    train_cases = {case for a in abilities for case in train[a]}
    if held_out & train_cases:
        raise SystemExit("split overlap")

    previous = set()
    if args.previous:
        previous = {m["base_case_id"] for m in json.loads(args.previous.read_text())}
    picked = select(train, abilities, args.round, previous, args.focus)
    if args.quick:
        picked = quick(picked, abilities)
    if {row["base_case_id"] for row, _ in picked} & (previous | held_out):
        raise SystemExit("split overlap")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    request = write_request(args, picked)
    meta = [
        {
            "id": row["id"],
            "base_case_id": row["base_case_id"],
            "ability": row["ability"],
            "language": row["language"],
        }
        for row, _ in picked
    ]
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta) + "\n")
    for name, rows in (
        (args.output_declaration["splits"]["val"]["path"], val),
        (args.output_declaration["splits"]["test"]["path"], test),
        ("focus.jsonl", focus_eval),
        ("calib.jsonl", calib),
    ):
        output = args.out_dir / name
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.dataset:
        write_dataset(args, picked, commit)

    size = (args.out_dir / "request.json").stat().st_size
    print(f"request.json: {request['request_id']}, {len(picked)} rows, {size:,} bytes")
    by_ability = collections.Counter(m["ability"] for m in meta)
    print("by ability:", dict(sorted(by_ability.items())))
    print("by language:", dict(collections.Counter(m["language"] for m in meta)))
    print(
        f"val rows: {len(val)}, test rows: {len(test)}, {len(focus_eval)} (focus.jsonl), "
        f"{len(calib)} (calib.jsonl)"
    )


if __name__ == "__main__":
    main()
