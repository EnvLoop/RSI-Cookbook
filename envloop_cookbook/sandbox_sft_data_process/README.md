# Filter and normalize SFT data

Process six synthetic JSONL records with `envloop/sft-data-process`. The example
checks formatting, tool calls, and completeness, then keeps allowlisted message
tags and adds an empty thinking block to assistant answers without one. Tool
calls in the fixture are data. The Recipe validates them without invoking tools.

## Run locally

Set `COOKBOOK` to the absolute path to this checkout. From a source checkout of
`envloop-recipe` that contains the SFT Recipe, run the following.

```bash
out=$(mktemp -d)
uv run --locked python -m envloop_recipe.recipes.data_process \
  --input "$COOKBOOK/envloop_cookbook/sandbox_sft_data_process/records.jsonl" \
  --config "$COOKBOOK/envloop_cookbook/sandbox_sft_data_process/pipeline.json" \
  --workers 2 --shard-bytes 256 --output-dir "$out/processed"
python3 "$COOKBOOK/envloop_cookbook/sandbox_sft_data_process/example.py" verify \
  --summary "$out/processed/summary.json" --records "$out/processed/records.jsonl"
```

## Run on EnvLoop

Use Python 3.12+ and an `envloop-cli[asset]` installation that supports Dataset
and Recipe publishing. Configure your target project's `ENVLOOP_BASE_URL`,
`ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, and `ENVLOOP_PROJECT_ID`. Run
`el auth status --check --json` and confirm access to that project. This run
creates a private input Dataset and a private output Dataset in the target
project through one CPU Sandbox Job capped at USD 1. It also creates a private
Recipe revision if you publish the source below.

Use the available `envloop/sft-data-process` revision or publish from a committed
`envloop-recipe` checkout.

```bash
el recipe create --directory envloop_recipe/recipes/data_process \
  --revision FULL_COMMIT --visibility private --wait --json
```

Take `asset.name`, `asset.manifest_sha256`, and the source commit from the ready
Recipe revision. Use `el runner get envloop/bash --json` for the Runner name
and full revision. Use a fresh `VERSION` and a writable `NAMESPACE` in the
target project.

From the cookbook checkout, set `RUNNER` to `envloop/bash@FULL_COMMIT` and
`RECIPE` to `envloop/sft-data-process@MANIFEST_SHA256`, and `RECIPE_COMMIT` to
the full source commit for that revision. The input Dataset uses the fixture
from the cookbook checkout's current Git commit.

```bash
out="outputs/sft-data-process-$VERSION"
python3 envloop_cookbook/sandbox_sft_data_process/example.py prepare --output "$out" \
  --namespace "$NAMESPACE" --version "$VERSION" --runner "$RUNNER" \
  --recipe "$RECIPE" --recipe-commit "$RECIPE_COMMIT"
el dataset create --file "$out/dataset.json" --directory "$out/input" \
  --visibility private --wait --json > "$out/input-receipt.json"
```

Check `input-receipt.json` reports a ready Dataset before submitting.

```bash
el job submit --type sandbox --spec "$out/request.json" --json > "$out/submitted.json"
```

Save the `job_id` and reuse `request.json` with its original request ID if the
submit response is interrupted.

## Verify the output

Read Job status with `el job get JOB_ID --json`, then use `el job result JOB_ID
--json` and `el trial list --job-id JOB_ID --json` after success. Find the
artifact with `el trial artifact list --trial-id TRIAL_ID --json`. Download it
and verify the output Dataset.

```bash
el trial artifact download --ref ARTIFACT_ID --output "$out/artifacts" --json
el dataset get "envloop://datasets/$NAMESPACE/sft-demo-clean@$VERSION" --json
el dataset download "envloop://datasets/$NAMESPACE/sft-demo-clean@$VERSION" \
  --config default --split train --output "$out/clean" --json
```

Check `dataset-receipt.json` against the Dataset lookup. The output must be
private and `ready` with `details.native_registered` and `details.native_ready`
both true. Check `details.tags.job_id` matches the submitted Job. Run
`example.py verify` with `--summary` and `--records` pointing to the downloaded
`summary.json` and `records.jsonl`.
Verify `cleanup.status` is `released` with `el trial result TRIAL_ID --json`.

The expected summary reads six records, accepts three, rejects three, and
reports zero errors. The rejection reasons are `invalid_role`,
`invalid_tool_call`, and `missing_final_answer`, one of each. The accepted
records preserve their source order, including the matched tool response and
the answer that already had thinking. This is a data preparation example.
Tool-bearing records require a downstream consumer that supports tool messages.

## Judge assistant thinking with Qwen3.8-27B

Use a published revision that contains `envloop/llm-judge`. Set
`INFERENCE_RECIPE` to the ready `envloop/qwen38-27b-vllm@MANIFEST_SHA256` in
your target environment. Use a fresh `VERSION`. The Bash Runner revision must
grant Trial `data = "write"` and `inference = "invoke"` permissions. The Judge
uses that Trial credential and the Inference Job's relative API address.

```bash
out="outputs/sft-judge-$VERSION"
python3 envloop_cookbook/sandbox_sft_data_process/judge.py --output "$out" \
  --namespace "$NAMESPACE" --version "$VERSION" --runner "$RUNNER" \
  --recipe "$RECIPE" --recipe-commit "$RECIPE_COMMIT" \
  --inference-recipe "$INFERENCE_RECIPE"
```

The script starts one billable H100 Inference Job, waits up to 1500 seconds for
the service to become ready, and submits the CPU Sandbox. On exit it stops any
active jobs it created and polls for confirmed GPU release. `jobs.json` records
both Job IDs. `inference-release.json` records `service_status=DELETED`,
`cleanup_confirmed=true`, and zero active and ready replicas on success. If the
driver is forcibly killed, use the recorded IDs to stop and verify the jobs.

The three synthetic records cover related thinking across two assistant turns,
unrelated thinking paired with a correct final answer, and an answer without
thinking. The Judge uses each turn's preceding conversation, including any tool
results. A score of `0` in any evaluated turn rejects the record. Turns with
empty or absent thinking pass through without a model call. A malformed model
reply fails the processing job.

Download the cleaned Dataset and Sandbox Trial Artifact using the commands
above. `judgments.jsonl` contains the original byte offset, assistant turn
number, `relevant`, binary `score`, and model explanation for every judged
turn in the completed scan. Verify that the data, summary, and audit agree.

```bash
python3 envloop_cookbook/sandbox_sft_data_process/example.py verify \
  --summary "$out/artifacts/summary.json" --records "$out/clean/records.jsonl" \
  --judgments "$out/artifacts/judgments.jsonl"
```
