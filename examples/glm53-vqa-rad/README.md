# GLM-5.3-Flash medical image LoRA and independent evaluation

This example follows the public-asset preflight, CLI execution and cleanup pattern
in the PCB-Bench example (cookbook PR #5). It runs a complete workflow through
`el`, without importing platform internals or modifying a Runner:

1. Verify API access and the pinned Bash Runner, Train Recipe and Inference Recipe.
2. Verify or upload the fixed image-disjoint VQA-RAD Dataset: 64 training rows and
   16 held-out rows, eight closed and eight open questions on distinct images.
3. Run 32 multimodal attention-LoRA SFT steps and verify the worker-published
   Checkpoint's producer, downloaded hashes and fixed base model identity.
4. Start a separate base Inference Job and score all 16 held-out questions through
   `el job chat`, then stop the Job and confirm resource release.
5. Start a new Inference Job with `inputs.checkpoint`, reload the published LoRA,
   score the identical questions and confirm resource release.
6. Write paired answers, exact match, token F1, frozen requests and cleanup receipts.
   Success requires a strictly positive held-out exact-match gain.

Training-process evaluation is deliberately omitted from this workflow. Both
reported score sets come from independent public inference calls. Passing this
small subset is a pipeline/quality check, not an official VQA-RAD or clinical
benchmark. Patient identifiers are unavailable. Do not tune on these held-out
questions or present the subset's improvement as statistical significance.

## Prerequisites and data preparation

Use Python 3.12+ and a project-scoped local or staging API key. Install
`envloop-cli[asset,chat]` and Pillow in an independent environment. Keep credentials
in the corresponding `ENVLOOP_LOCAL_*` or `ENVLOOP_STAGING_*` environment variables.
The script uses an isolated CLI home and never falls back to a global identity.

The official base is pinned to
`zai-org/GLM-5.3-Flash@eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`.
VQA-RAD is CC0-1.0 and pinned to
`flaviagiammarino/vqa-rad@bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9`.
Use the official Recipe's `prepare_vqa_rad.py` rather than inventing a new split.
Its fixed algorithm removes every image appearing in the full test split before
sampling training data, verifies the source Parquet hashes, and performs real
GLM processor/collator checks on CPU.

Clone `EnvLoop/envloop-recipe`, including the NF4 inference source commit
`1632750ae4c80b15e2eee09f16ff387f24e3d6b6`. Keep its history available: data
preparation remains pinned to `91b704a15a2738773c4b96f26a51d1cb54a2d3a4`.
The preparation helper reads its Git
objects into a temporary source closure, so uncommitted changes and the active
branch do not change the split. Install the compatible CPU preparation packages
in a separate environment; Unsloth and CUDA packages are unnecessary here:

```bash
python -m pip install "envloop-cli[asset,chat]" "torch==2.13.0" "torchvision==0.28.0" \
  "transformers==5.17.0" "trl==0.29.1" "pillow==13.0.0" \
  "pyarrow==25.0.1" "huggingface-hub==1.33.0" "hf-xet==1.7.0"
python examples/glm53-vqa-rad/prepare.py --recipe-source "$RECIPE_SOURCE" \
  --output outputs/glm53-prepared --cache-dir outputs/glm53-hf-cache
```

The helper downloads only Parquet data and processor/tokenizer metadata from the
fixed revisions. It does not download model weights or allocate a GPU. Source
filenames and hashes are declared by the official `prepare_vqa_rad.py`.

The prepared directory contains `train/records.jsonl`,
`validation/records.jsonl` and `preparation.json`. `--plan` verifies the row
identities, image disjointness and balanced held-out set, prints hashes and
resources, and does not contact the platform:

```bash
python examples/glm53-vqa-rad/run.py --plan --data-dir outputs/glm53-prepared
```

## Published assets and execution

Copy `assets.toml` and configure immutable Runner/Recipe refs visible to your own
project. The Runner must be a ready `envloop/bash` revision with inference and
training support and the pinned vLLM 0.33.0 execution image. Publish
`envloop_recipe/recipes/train/glm53-flash-unsloth-sft` and
`envloop_recipe/recipes/inference/glm53-flash-vlm` from a
full committed source revision using `el recipe create --directory DIRECTORY
--revision FULL_COMMIT --wait`; fill in the returned immutable URIs. Publication
does not run a GPU Job. A ready Recipe from another project still requires access.

```bash
export ENVLOOP_LOCAL_BASE_URL=http://127.0.0.1:YOUR_PORT/api
export ENVLOOP_LOCAL_API_KEY="..."
export ENVLOOP_LOCAL_WORKSPACE_ID="..."
export ENVLOOP_LOCAL_PROJECT_ID="..."

python examples/glm53-vqa-rad/run.py --env local --config glm53-assets.toml \
  --check --output outputs/glm53-preflight
python examples/glm53-vqa-rad/run.py --env local --config glm53-assets.toml \
  --data-dir outputs/glm53-prepared --confirm-paid --max-cost-usd 80 \
  --output outputs/glm53-full
```

For staging, change `--env` and set the four `ENVLOOP_STAGING_*` values. This
example does not operate production.

The example defaults to four H200 GPUs for vLLM, two for training and the reference,
512 GiB host RAM and 32 GiB shared memory. Set `--inference-gpus`, `--memory-gib`
and `--shm-gib` to change the actual JobSpecs; vLLM tensor parallelism follows
the requested GPU count. Use `--plan` to inspect these requests before execution.
Host RAM is separate from GPU memory. Check loading peaks when reducing either.
Use `--inference-image REGISTRY/IMAGE@sha256:DIGEST` to select a tested vLLM
image through the JobSpec. This override applies to the vLLM evaluations.
Supply `--dataset IMMUTABLE_URI` to reuse a
published Dataset; both downloaded splits must match the local prepared bytes.
To complete independent evaluation of an existing training run without paying to
train again, also pass `--checkpoint IMMUTABLE_CHECKPOINT_URI`. The checkpoint
must be a durable worker publication, not external model metadata.

For a training-runtime reference, also publish
`envloop_recipe/recipes/inference/glm53-flash-nf4-baseline`, set `assets.baseline`
to its immutable URI, and pass `--compare-baseline`. This runs two additional
Inference Jobs, one base and one with the same published adapter, using the
training Recipe's Unsloth/Transformers NF4 loader and generation path. All four
Jobs receive the same 16 questions and image bytes. The reference Jobs run first
so a reference-runtime failure stops before allocating the larger vLLM Jobs.
The report includes reference
scores and paired predictions; acceptance additionally requires every normalized
greedy answer to agree with the corresponding vLLM answer. This checks public
outputs on the fixed subset; it does not establish logit or kernel equivalence.
The Unsloth Recipe is a temporary reference; the normal inference path uses vLLM.

## Resources, costs and failure handling

Training uses 2×H200 with Unsloth NF4, 32 CPUs, 512 GiB host RAM, 700 GiB disk,
32 GiB shared memory, rank-8 language-attention LoRA, microbatch 1 and accumulation
4. The frozen vision tower is still used for image-conditioned SFT.

Each vLLM inference Job uses 4×H200 with an NF4 base, the same RAM/disk,
tensor parallelism 4, one concurrent sequence and 4096 context tokens. The shared
vLLM runtime's prebuilt GLM LoRA capability handles the fused projection mapping.
The Recipe converts the pinned official block-FP8 source to BF16 before NF4
quantization, retaining the training loader's parameter boundaries and double
quantization statistics before tensor-parallel slicing. GLM MLA projections use
the dequantized NF4 values in BF16 for fusion and LoRA; MoE weights stay packed
NF4, and source modules excluded from conversion stay BF16. The NF4 base is
reconstructed at startup and is not bundled with the adapter. The temporary
Unsloth reference uses 2×H200 with the same RAM and disk. Jobs run sequentially.
Both inference Jobs use the same fixed empty-thinking GLM template, temperature
0 and a 64-token answer limit. Images use the training Recipe's RGB conversion
and 262144-pixel LANCZOS bound, then lossless PNG data URLs; paired answers record
and compare the exact request-image hashes. Empty or truncated
answers fail acceptance rather than being silently excluded.
Requests use each Job's public model alias; response model identifiers are
recorded separately and must remain consistent within that Job. The first image
request allows 300 seconds for cold kernel compilation; subsequent requests
allow 120 seconds.

The complete workflow has a four-hour wall-clock deadline and automatic retries
are disabled. Training has a 90-minute JobSpec timeout. Inference endpoints do not
accept `params.timeout_seconds`; the caller enforces a 90-minute deadline for
each Job and stops it through the public API. Set `--job-timeout-seconds 2400`
to enforce a 40-minute deadline for every Job, including training. Image pulling, model
downloading and model loading consume paid time. The `--max-cost-usd` guard reads
platform-reported costs with a 10% stopping margin; this is not a hard real-time
Provider invoice cap. Account charging, platform credit and actual cloud spend
are different quantities. Check current offers and ensure the account has funds
before starting. The example does not recharge accounts or manage payment cards.

Every inference evaluation releases its Job in `finally`. The outer cleanup
also covers failures, submission recovery, Ctrl-C and SIGTERM, and records an
error unless terminal state, `cleanup_confirmed`, deleted service and zero active
replicas are all observed. A kill or machine outage can bypass local cleanup:
retain the request/Job receipts and stop those exact Jobs through `el job stop`.
There is no automatic retraining or resubmission on a failed gain assertion.

Receipts and data stay under the selected fresh output directory with private
permissions. Do not commit API keys, real receipts or generated datasets.
