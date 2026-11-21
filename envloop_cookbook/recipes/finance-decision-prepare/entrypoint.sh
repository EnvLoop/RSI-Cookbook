#!/usr/bin/env bash
# envloop/finance-decision-prepare Recipe entry (ABI envloop.recipe/1), started by the
# envloop/bash Runner as `bash "$ENVLOOP_RECIPE_ROOT/entrypoint.sh"` with the five-file handoff.
#
# 1. Read the Job identity and Recipe parameters (stdlib only).
# 2. Use the image's Python to download and verify the pinned Hugging Face source, select rows, write the record
#    Dataset and the held-out files (envloop_recipe.recipes.finance.finance-decision-prepare.prepare).
# 3. Publish the Dataset with `el dataset create`, retrying only an unfinished native
#    publication with exactly the same input, and require a ready receipt.
# 4. Copy the declared outputs and write result.json.
#
# The EnvLoop connection comes only from the Trial credential the platform injects
# (ENVLOOP_BASE_URL, ENVLOOP_API_KEY, ENVLOOP_WORKSPACE_ID, ENVLOOP_PROJECT_ID). The CLI home is
# private, so no login saved elsewhere is used, and the key never appears in arguments or logs.
set +x
set -euo pipefail

: "${ENVLOOP_RECIPE_ROOT:?}" "${ENVLOOP_PARAMS_FILE:?}" "${ENVLOOP_INPUTS_FILE:?}" "${ENVLOOP_OUTPUT_DIR:?}"
for name in ENVLOOP_BASE_URL ENVLOOP_API_KEY ENVLOOP_WORKSPACE_ID ENVLOOP_PROJECT_ID; do
    if [[ -z "${!name:-}" ]]; then
        printf 'FINANCE_PREPARE_CONNECTION_MISSING %s\n' "$name" >&2
        exit 2
    fi
done

for name in ENVLOOP_DATA_CLI ENVLOOP_DATA_PYTHON; do
    if [[ -z "${!name:-}" || "${!name}" != /* || ! -f "${!name}" ]]; then
        printf 'FINANCE_PREPARE_DATA_TOOL_MISSING %s\n' "$name" >&2
        exit 2
    fi
done

recipe_root="$ENVLOOP_RECIPE_ROOT"
state_dir="$(mktemp -d "${TMPDIR:-/tmp}/finance-prepare.XXXXXXXX")"
trap 'rm -rf -- "$state_dir"' EXIT
export ENVLOOP_HOME="$state_dir/envloop-home"
# The Recipe's own modules; -P keeps the working directory off sys.path.
export PYTHONPATH="$recipe_root${PYTHONPATH:+:$PYTHONPATH}"

python3 -P -m envloop_recipe.recipes.finance.finance-decision-prepare.prepare_settings > "$state_dir/settings"
settings=()
while IFS= read -r -d '' setting; do
    settings+=("$setting")
done < "$state_dir/settings"
dataset="${settings[0]}"
publication_timeout="${settings[1]}"
job_id="${settings[2]}"
prepare_args=("${settings[@]:3}")

prepared="$state_dir/prepared"
python3 -P -m envloop_recipe.recipes.finance.finance-decision-prepare.prepare "${prepare_args[@]}" \
    --out-dir "$prepared" --cache-dir "$state_dir/hf-cache"

publication_key="$(python3 -P -c '
import hashlib, pathlib, sys
manifest_sha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
print("finance-" + hashlib.sha256((sys.argv[2] + "\0" + manifest_sha).encode()).hexdigest())
' "$prepared/dataset/manifest.json" "$job_id")"
upload=("$ENVLOOP_DATA_PYTHON" -I -S "$ENVLOOP_DATA_CLI" dataset create --ref "envloop://datasets/$dataset"
        --file "$prepared/dataset/manifest.json"
        --directory "$prepared/dataset/files"
        --tags "job_id:$job_id"
        --idempotency-key "$publication_key" --wait --json)
deadline=$((SECONDS + publication_timeout))
# The CLI documents exact-input retry for an unfinished native publication: the prepared
# bytes, immutable Dataset reference, Job tag and idempotency key stay unchanged.
status=1
: > "$state_dir/upload-error.txt"
while (( SECONDS < deadline )); do
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || break
    # Use the stdlib on both Linux and macOS; terminate the owned command group
    # on expiry so CLI children cannot outlive the private state directory.
    if python3 -P -c '
import os, signal, subprocess, sys
process = None
interrupted = 0
def stop(status):
    global interrupted
    interrupted = status
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    sys.exit(status)
for signum in (signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, lambda received, frame: stop(128 + received))
if interrupted:
    sys.exit(interrupted)
process = subprocess.Popen(sys.argv[2:], start_new_session=True)
if interrupted:
    stop(interrupted)
try:
    status = process.wait(timeout=int(sys.argv[1]))
except subprocess.TimeoutExpired:
    stop(124)
sys.exit(status if status >= 0 else 128 - status)
' "$remaining" "${upload[@]}" > "$state_dir/dataset-receipt.json" 2> "$state_dir/upload-error.txt"; then
        status=0
        break
    else
        status=$?
    fi
    IFS= read -r error_title < "$state_dir/upload-error.txt" || true
    [[ "$error_title" == 'Error: ASSET_NATIVE_INCOMPLETE' ]] || break
    sleep 2
done
if [[ "$status" -ne 0 ]]; then
    cat -- "$state_dir/upload-error.txt" >&2
    exit "$status"
fi
# A zero exit is not enough: the receipt must be a ready, registered Dataset.
python3 -P -c '
import json, sys
receipt = json.load(open(sys.argv[1]))
asset = receipt.get("asset") if isinstance(receipt, dict) else None
details = asset.get("details") if isinstance(asset, dict) else None
identity = asset.get("asset_id") if isinstance(asset, dict) else None
if not (isinstance(asset, dict) and asset.get("type") == "dataset" and asset.get("status") == "ready"
        and isinstance(details, dict) and details.get("native_ready") is True
        and details.get("native_registered") is True and isinstance(identity, str) and identity):
    sys.exit("FINANCE_PREPARE_RECEIPT_INCOMPLETE")
tags = details.get("tags")
if asset.get("uri") != sys.argv[3] or not isinstance(tags, dict) or tags.get("job_id") != sys.argv[2]:
    sys.exit("FINANCE_PREPARE_RECEIPT_IDENTITY_MISMATCH")
' "$state_dir/dataset-receipt.json" "$job_id" "envloop://datasets/$dataset"

# Keep the public receipt, training bytes and held-out files; cache and request.json stay private.
for split in train val test; do
    mkdir -p -- "$ENVLOOP_OUTPUT_DIR/$split"
    cp -- "$prepared/dataset/files/$split/records.jsonl" "$ENVLOOP_OUTPUT_DIR/$split/records.jsonl"
done
for name in focus.jsonl calib.jsonl train_meta.json; do
    cp -- "$prepared/$name" "$ENVLOOP_OUTPUT_DIR/$name"
done
cp -- "$state_dir/dataset-receipt.json" "$ENVLOOP_OUTPUT_DIR/dataset-receipt.json"
python3 -P -c '
import json, os, sys
out = sys.argv[1]
def rows(name):
    with open(os.path.join(out, name), "rb") as stream:
        return sum(1 for _ in stream)
metrics = {"train_rows": rows("train/records.jsonl"), "val_rows": rows("val/records.jsonl"),
           "test_rows": rows("test/records.jsonl"),
           "focus_rows": rows("focus.jsonl"), "calib_rows": rows("calib.jsonl")}
with open(os.path.join(out, "result.json"), "w") as stream:
    json.dump({"status": "succeeded", "metrics": metrics}, stream, sort_keys=True)
' "$ENVLOOP_OUTPUT_DIR"
