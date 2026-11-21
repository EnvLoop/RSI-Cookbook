"""Recipe parameters of `envloop/finance-decision-prepare` -> the preparation command line.

Runs before the Recipe installs its dependencies, so it imports only the standard library.
`entrypoint.sh` calls `python3 -m envloop_recipe.recipes.finance.finance-decision-prepare.prepare_settings`; it reads the platform
handoff (`ENVLOOP_JOB_FILE`, `ENVLOOP_PARAMS_FILE`, `ENVLOOP_INPUTS_FILE`) and prints NUL-separated fields:
the Dataset identity, the publication deadline in seconds, the Job ID, then the `envloop_recipe.recipes.finance.finance-decision-prepare.prepare`
arguments. Invalid settings exit 2 with a message on stderr, before anything is installed.
"""
import json
import os
import re
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

# Dataset splits follow train/validation/test semantics; val is the validation split.
DATASET: dict[str, Any] = {
    "name": "envloop/finance-decision",
    "type": "record",
    "config": "default",
    "splits": {
        "train": {"path": "train/records.jsonl",
                  "description": "Selected training records with messages, IDs, ability and language."},
        "val": {"path": "val/records.jsonl",
                "description": "Validation records for tuning and candidate selection; disjoint from train and test."},
        "test": {"path": "test/records.jsonl",
                 "description": "Held-out records for final evaluation after candidate selection; disjoint from train and val."},
    },
}
# Round two reads the round-one train_meta.json from this generic envloop/bash input slot.
PREVIOUS_SLOT = "artifact"
DATASET_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*@[0-9A-Za-z.+-]+")
REVISION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
ABILITY_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
MAX_PUBLICATION_SECONDS = 3300
JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class SettingsError(ValueError):
    pass


def _value(params: dict[str, Any], name: str, kind: type, default: Any) -> Any:
    value = params.get(name, default)
    if type(value) is not kind:
        raise SettingsError(f"{name} must be a {kind.__name__}")
    return value


def settings(params: Any, inputs: Any, *, new_version: Callable[[], str] = lambda: str(uuid.uuid4())
             ) -> tuple[str, int, list[str]]:
    """(Dataset identity, publication deadline, prepare argv) from the merged Recipe parameters."""
    if not isinstance(params, dict) or not isinstance(inputs, dict):
        raise SettingsError("the parameter and input handoff files must hold JSON objects")
    round_number = _value(params, "round", int, 1)
    if round_number not in (1, 2):
        raise SettingsError("round must be 1 or 2")
    quick = _value(params, "quick", bool, True)
    revision = _value(params, "source_revision", str, "v1.0.0")
    if not REVISION_PATTERN.fullmatch(revision):
        raise SettingsError("source_revision must be a Hugging Face revision")
    focus = params.get("focus", [])
    if not isinstance(focus, list) or not all(isinstance(item, str) and ABILITY_PATTERN.fullmatch(item)
                                              for item in focus):
        raise SettingsError("focus must be a list of ability names")
    dataset = _value(params, "output_dataset", str, "") or DATASET["name"] + "@" + new_version()
    if not DATASET_PATTERN.fullmatch(dataset):
        raise SettingsError("output_dataset must look like NAMESPACE/NAME@VERSION")
    timeout = _value(params, "publication_timeout_seconds", int, 600)
    if not 1 <= timeout <= MAX_PUBLICATION_SECONDS:
        raise SettingsError(f"publication_timeout_seconds must be from 1 to {MAX_PUBLICATION_SECONDS}")
    argv = ["--round", str(round_number), "--revision", revision, "--dataset", dataset]
    if quick:
        argv.append("--quick")
    for ability in focus:
        argv += ["--focus", ability]
    parent = _value(params, "parent_checkpoint", str, "")
    if round_number == 2:
        if not parent:
            raise SettingsError("round two requires parent_checkpoint")
        slot = inputs.get(PREVIOUS_SLOT)
        if not isinstance(slot, dict) or not isinstance(slot.get("path"), str):
            raise SettingsError(f"round two requires the round-one selection in the {PREVIOUS_SLOT} input")
        previous = Path(slot["path"]) / "train_meta.json"
        if not previous.is_file():
            raise SettingsError(f"the {PREVIOUS_SLOT} input has no train_meta.json")
        argv += ["--previous", str(previous), "--parent-checkpoint", parent]
    elif parent:
        raise SettingsError("parent_checkpoint is for round two only")
    return dataset, timeout, argv


def _unique_job_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError
    return value


def _invalid_job_constant(value: str) -> NoReturn:
    raise ValueError


def main() -> int:
    try:
        job = json.loads(Path(os.environ["ENVLOOP_JOB_FILE"]).read_text(),
                         object_pairs_hook=_unique_job_object, parse_constant=_invalid_job_constant)
        job_id = job.get("job_id") if isinstance(job, dict) else None
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError
    except (KeyError, OSError, ValueError, RecursionError):
        print("FINANCE_PREPARE_JOB_ID_INVALID", file=sys.stderr)
        return 2
    try:
        documents = [json.loads(Path(os.environ[name]).read_text())
                     for name in ("ENVLOOP_PARAMS_FILE", "ENVLOOP_INPUTS_FILE")]
        dataset, timeout, argv = settings(*documents)
    except (KeyError, OSError, json.JSONDecodeError):
        print("RECIPE_HANDOFF_INVALID", file=sys.stderr)
        return 2
    except SettingsError as error:
        print(f"RECIPE_PARAMS_INVALID {error}", file=sys.stderr)
        return 2
    sys.stdout.write("\0".join([dataset, str(timeout), job_id, *argv]) + "\0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
