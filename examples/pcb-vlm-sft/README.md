# PCB-Bench image-text SFT

Run the complete PCB-Bench Task 2 workflow through the public EnvLoop API:

1. Read the fixed PCB-Bench questions and board images.
2. Publish and verify a 60-row private training Dataset.
3. Evaluate the pinned Qwen3.8-27B base model on 20 dev and 20 held-out questions.
4. Run 120 LoRA SFT steps with the cookbook Train Recipe.
5. Verify the worker-published Checkpoint.
6. Evaluate the adapter with the cookbook Inference Recipe and compare every answer with the base run.
7. Release every GPU Job and write JSON receipts under `outputs/pcb-vlm-sft/`.

The reference staging run uses the same data split, model revision, engine snapshot,
one-H100 resources, and 120-step settings as EliAgent PR 1004. Its held-out
character-set F1 changed from `0.577330` to `0.762513`, a `+0.185183` gain.

## Prerequisites

Use Python 3.12 or newer. Install the public CLI with asset and chat support plus
Pillow for image preparation:

```bash
python -m pip install "envloop-cli[asset,chat]" pillow
```

The project must have a ready `envloop/bash` Runner. The script publishes the two
cookbook Recipes into the selected project and uses the project-scoped API key.

Clone the fixed PCB-Bench source checkout once. The script reads the source with
Git and does not modify it:

```bash
git clone --filter=blob:none --no-checkout https://github.com/digailab/PCB-Bench.git outputs/PCB-Bench
git -C outputs/PCB-Bench fetch origin 7a4e48505c3f80b107dd798ee9ff71898886f4a9
```

## Staging

Set credentials for the staging workspace and project. Keep the API key in the
environment or a secret manager:

```bash
export ENVLOOP_STAGING_BASE_URL=https://api.staging.envloop.ai
export ENVLOOP_STAGING_API_KEY="..."
export ENVLOOP_STAGING_WORKSPACE_ID="..."
export ENVLOOP_STAGING_PROJECT_ID="..."
export EL="$(command -v el)"
el auth status --check --json
```

Run the complete workflow from the repository root:

```bash
python examples/pcb-vlm-sft/run.py \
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

A run must finish with the staging GPU Jobs released. The reference run produced
these aggregate scores:

| Split | Base F1 | LoRA F1 | Delta |
|---|---:|---:|---:|
| dev | 0.553126 | 0.779904 | +0.226778 |
| eval | 0.577330 | 0.762513 | +0.185183 |

## Local validation

Use the same command with `--env local` and the local `ENVLOOP_*` variables.
Provide the local public `/api` URL and a local project key. The workflow keeps
its output and CLI home under `outputs/pcb-vlm-sft/`.

## Recipe publication

The two package directories are:

- `envloop_cookbook/recipes/pcb-vlm-sft/train`
- `envloop_cookbook/recipes/pcb-vlm-sft/inference`

The vendored `envloop_recipe/engines` snapshot is pinned to
`75f5b0cd8a17eb863c2fb32320fbcfcee99e7ec2`, the source used for the PR 1004
staging run. The example publishes immutable Recipe versions from the cookbook
commit, then resolves and verifies those exact manifests before creating Jobs.
