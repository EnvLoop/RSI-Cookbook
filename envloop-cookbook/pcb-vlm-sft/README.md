# PCB-Bench image-text SFT

Run PCB-Bench Task 2 with `el` and a project-scoped EnvLoop API key.

1. Read the fixed PCB-Bench questions and board images.
2. Evaluate Qwen3.8-27B on 20 dev and 20 held-out questions using `el job chat`.
3. Verify a pinned public 60-row training Dataset or prepare a private copy for local or staging use.
4. Submit 120 LoRA SFT steps using the pinned training Recipe.
5. Verify the worker-published Checkpoint.
6. Serve the adapter using `envloop/qwen38-27b-vlm` and score the same 40 questions.
7. Release every GPU Job and write JSON receipts under `outputs/pcb-vlm-sft/`.

The example uses the fixed data split, model revision, one-H100 resources, and
120-step settings from EliAgent PR #1004. That run improved held-out character-set
F1 from `0.577330` to `0.762513` (`+0.185183`).

## Prerequisites

Use Python 3.12 or newer. Install the public CLI with asset and chat support plus
Pillow for image preparation:

```bash
python -m pip install "envloop-cli[asset,chat]" pillow
```

[`assets.toml`](assets.toml) pins the platform's `envloop/bash` Runner and both
published Recipes. The default Recipe versions are available to the staging
smoke project. To run in another project, make the Recipes visible to that
project or pass `--config PATH` with the immutable refs for its compatible,
already-published Runner and Recipes. Use `el recipe list --name RECIPE_NAME`
to find versions visible to your API key.

Clone the fixed PCB-Bench source checkout once. The script reads the source with
Git and does not modify it:

```bash
git clone --filter=blob:none --no-checkout https://github.com/digailab/PCB-Bench.git outputs/PCB-Bench
git -C outputs/PCB-Bench fetch origin 7a4e48505c3f80b107dd798ee9ff71898886f4a9
```

## Staging

Set credentials for the staging workspace and project. Keep the API key in the
environment or a secret manager.

```bash
export ENVLOOP_STAGING_BASE_URL=https://api.staging.envloop.ai
export ENVLOOP_STAGING_API_KEY="..."
export ENVLOOP_STAGING_WORKSPACE_ID="..."
export ENVLOOP_STAGING_PROJECT_ID="..."
```

Check API access and exact asset versions from the repository root. This check
does not submit Jobs.

```bash
python envloop-cookbook/pcb-vlm-sft/run.py --env staging --check --output outputs/pcb-preflight
```

Run the complete workflow using a fresh output directory.

```bash
python envloop-cookbook/pcb-vlm-sft/run.py \
  --env staging \
  --pcb-source outputs/PCB-Bench \
  --confirm-paid \
  --max-cost-usd 50
```

The command records Recipe, Dataset, Train Job, Inference Jobs, Trials,
Checkpoint, loss, cleanup, and per-question scores in
`outputs/pcb-vlm-sft/`. It exits nonzero if the public API authentication fails,
any published asset is not ready, a worker Checkpoint is not verified, a GPU
resource is not released, or the held-out F1 gain is below `+0.03`.

`--plan` verifies the source dataset and prints the fixed split without
connecting to the platform. Set `EL` or `--cli` if `el` is outside your `PATH`.

## Production

Set `ENVLOOP_PROD_BASE_URL=https://api.envloop.ai` and provide
`ENVLOOP_PROD_API_KEY`, `ENVLOOP_PROD_WORKSPACE_ID`, and
`ENVLOOP_PROD_PROJECT_ID` for your own project. Use a copy of `assets.toml`
with the production public Runner and Recipe refs. In `[assets]`, set `dataset`
to the pinned public PCB-Bench Task 2 training Dataset URI and `dataset_sha256`
to its `train/records.jsonl` SHA-256. The bundled config points at the staging
versions. The PCB-Bench Git checkout supplies the held-out questions and their
board images for scoring.

```bash
python envloop-cookbook/pcb-vlm-sft/run.py --env prod --config pcb-prod.toml \
  --check --output outputs/pcb-prod-preflight
python envloop-cookbook/pcb-vlm-sft/run.py --env prod --config pcb-prod.toml \
  --pcb-source outputs/PCB-Bench --confirm-paid --max-cost-usd 50 \
  --output outputs/pcb-prod
```

Production preflight requires a public Runner and training Dataset, and verifies
the Dataset download. Use public Recipe versions or versions owned by your
project. Jobs use that project's API key and budget.

### Compare the SFT trainers

Set `assets.train` to a pinned `envloop/train-sft` version. Use the same PCB
Dataset, Qwen3.5-4B revision, and digest-pinned unified image for both runs. The
image must include Swift. Set `UNIFIED_IMAGE` to its full image reference.

```bash
for trainer in trl swift; do
  python envloop-cookbook/pcb-vlm-sft/run.py --env prod --config pcb-prod.toml \
    --pcb-source outputs/PCB-Bench --model qwen35-4b --trainer "$trainer" \
    --image "$UNIFIED_IMAGE" --train-only --max-steps 4 --confirm-paid \
    --max-cost-usd 10 --output "outputs/pcb-prod-$trainer" || exit
done
```

`--train-only` checks the selected engine and its version, finite loss at every
step, the published Checkpoint download, and GPU release. Omit it and use the
default 120 steps for the full workflow with held-out F1 evaluation.

## Local validation

Use `--env local` with the local `ENVLOOP_LOCAL_*` variables, public `/api`
URL, and a local project key. Pass `--config PATH` for the Runner and Recipe
versions published in that project. Each run uses a temporary private CLI home.

### Qwen3.5-4B

Set `assets.train` to your project's pinned `envloop/train-sft` Recipe and
`assets.inference` to its pinned `envloop/qwen35-4b-vllm` Recipe. The cookbook
supplies the selected model, its full revision, and LoRA targets to the shared
training Recipe. The 4B run uses the same PCB-Bench board split, rank-16 LoRA,
120 training steps and held-out F1 threshold as the 27B run.

```bash
python envloop-cookbook/pcb-vlm-sft/run.py --env local --model qwen35-4b \
  --config pcb-4b-local.toml --confirm-paid --output outputs/pcb-qwen35-4b
```

`--no-cost-cap` removes the cookbook's cost cap for an explicitly confirmed
local run. Platform billing and resource policies still apply.
