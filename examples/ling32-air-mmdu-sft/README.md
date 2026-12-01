# Ling-3.2-air: MMDU LoRA with an external Swift plugin

Train `inclusionAI/Ling-3.2-air` through the unified
`envloop/train-generic-sft` Recipe with `trainer = "swift"`. The model adapter
is delivered as a frozen Recipe plugin; the Swift installation stays at the
version pinned by the runtime image. The workflow accepts one node with four
or eight GPUs and verifies decreasing training loss, the worker's LoRA
Checkpoint, its downloaded bytes, and GPU release.

## Model, data, and resources

`assets.toml` pins the model revision, Bash Runner, unified SFT Recipe, and
runtime image digest. The Recipe plugin registers the image processor and
conversation template, loads the official FP8 weights as BF16, and trains
rank-8 LoRA on `q_proj` and `v_proj`. The text backbone is sharded with FSDP2;
vision parameters stay frozen. Images and image tokens are preserved in order.

The model has about 128 billion parameters in its full native model structure,
including its vision and auxiliary components. Its smaller active parameter
count does not determine the memory required for its weights. Start with
4×H200 or 8×H100, 64 CPU cores, 512 GiB host RAM, 700 GiB storage, and
64 GiB shared memory. The image's bundled attention kernels target Hopper GPUs.
Choose a budget that covers the platform's quoted worst-case cost for the
two-hour Trial limit; `--max-cost-usd` defaults to 100 for four H200 GPUs.
Use a higher explicit cap when selecting eight GPUs if admission requires it.

Data preparation reuses `../mmdu45k-vlm-sft/data.py`. Download the four source
files documented in that cookbook from `laolao77/MMDU` at
`a57aeb8a75c9d283a94db9198737337c04156488`. All source hashes are checked.
The deterministic selection keeps 32 long dialogues with 2–5 images, excludes
benchmark image overlap, and supervises the final assistant reply. The original
MMDU CC-BY-NC-4.0 license applies. This is a short regression on a subset;
it does not measure held-out quality or train an epoch over all 45k records.

## Prepare the project

Use Python 3.12+, `envloop-cli[asset]`, and Pillow. Set an independent API URL,
API key, Workspace, and Project for the selected `local` or `staging`
environment:

```bash
export ENVLOOP_LOCAL_BASE_URL="http://127.0.0.1:YOUR_PORT/api"
export ENVLOOP_LOCAL_API_KEY="YOUR_PROJECT_KEY"
export ENVLOOP_LOCAL_WORKSPACE_ID="YOUR_WORKSPACE"
export ENVLOOP_LOCAL_PROJECT_ID="YOUR_PROJECT"
```

The local platform must provide GPU scheduling, training output storage, and an
enforced funded billing account. Register image pull credentials in the
project settings if the pinned image is private. These are operator/project
setup steps; the cookbook does not read a user's global credentials or credit
an account automatically.

Publish the pinned Bash Runner into the project with platform authorization.
From an `EnvLoop/envloop-recipe` checkout at the plugin's committed revision,
publish the unified Recipe:

```bash
el recipe create --directory envloop_recipe/recipes/train/sft \
  --revision d4747c0667c6da2bc1c9df61bd440b4a60c49739 \
  --visibility private --wait
```

Use the immutable URI in the receipt in your own copy of `assets.toml`.
The Recipe source includes `envloop_recipe/recipes/train/sft/ling32_air.py`.
Its explicit `trust_remote_code = true` loads model code from the same frozen
Hugging Face revision as the weights. This example supports image inputs.

## Run

From this repository root:

```bash
python examples/ling32-air-mmdu-sft/run.py --plan
python examples/ling32-air-mmdu-sft/run.py --check \
  --config examples/ling32-air-mmdu-sft/assets.toml \
  --output outputs/ling32-check
python examples/ling32-air-mmdu-sft/run.py --confirm-paid \
  --config examples/ling32-air-mmdu-sft/assets.toml \
  --source /absolute/path/to/mmdu-source \
  --gpus 4 --gpu-type H200 --max-cost-usd 100 \
  --output outputs/ling32-run
```

Use a fresh output directory for each invocation. For eight GPUs, pass
`--gpus 8 --gpu-type H100` and a sufficient explicit budget. `--train-rows`
changes the deterministic subset size; the default run uses 32 optimizer
steps, batch size one per GPU, gradient checkpointing, an 8192-token limit,
and constant learning rate `2e-4`.

The script uses the public `el` CLI with a temporary private CLI home. It
publishes a private Dataset, resolves the exact training parameters, submits
one Train Job with retries disabled, and records the request before waiting.
It requires one finite native loss per step and compares the mean of the
last four losses against the first four. It also checks the worker Checkpoint's
Job/Trial provenance, verifies its download and the native metrics hash, and
waits for `cleanup_confirmed` after completion or a stop request.

`report.json` contains the separate loss, Checkpoint, and cleanup outcomes.
Request receipts, prepared images, downloaded Checkpoints, and service
credentials belong under ignored private output/state directories. Keep the
two source cookbooks together because preparation imports the sibling MMDU
data module.
