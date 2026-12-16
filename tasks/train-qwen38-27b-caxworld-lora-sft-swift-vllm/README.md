# CaxWorld desktop-action SFT with Swift LoRA

## Verify Dataset 1

`dataset1.py` verifies the original `datasets_last20sum/dataset1` training and
validation files plus all 12 original `datasets/dataset1/images` shards. Supply
the producer manifests for both paths. The verifier reads the source files in
place and reports counts, token lengths and PNG integrity, including assistant
completions that contain text without a tool call.

```bash
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/dataset1.py \
  --directory /path/to/dataset1 \
  --manifest /path/to/dataset1-source-manifest.json \
  --manifest /path/to/image-shard-manifest.json
```

Pass `--package-r2-snapshot /path/to/output` with the image shard manifest to
package the pinned R2 snapshot for private upload. The training and validation
files retain their original bytes. The second asset carries reversible chunks
of the original image tar files. Snapshot upload verifies the R2 ETags and
image manifest. Training requires the producer's SHA-256 for both JSONL files.

### Training profiles

| Setting | `h100-8` | `h200-4` (default) | `h200-8` |
| --- | --- | --- | --- |
| GPUs on one node | 8 × H100 | 4 × H200 | 8 × H200 |
| Swift FSDP2 ranks | 8 | 4 | 8 |
| Per-rank microbatch | 1 | 1 | 1 |
| Gradient accumulation steps | 4 | 8 | 4 |
| Global batch size | 32 | 32 | 32 |

Each profile uses BF16 with FSDP2 full sharding and activation checkpointing.
The 32,768-token context covers the original Dataset 1 training and validation
splits. The Qwen3.8 template masks the prompt, tool results, and prior turns
and supervises the final assistant completion. Two epochs over 20,000 training
rows give 1,250 optimizer steps. The LoRA configuration uses rank 16, alpha 32,
`q_proj` and `v_proj`, a learning rate of `0.0002`, cosine scheduling, and a 5%
warmup. Swift saves every optimizer step, validates every 125 steps, and retains
the latest three checkpoints plus the checkpoint with the lowest validation loss
locally. Use a Recipe revision that publishes each optimizer step as a durable
Checkpoint before allowing Swift to continue.
The SFT Recipe receives `min_pixels=65536`, `max_pixels=1048576` and
`enable_thinking=false`. The paired validation replay sends the same pixel
limits to vLLM. The pinned Qwen3.8 model supplies the vision patch and merge
geometry used to convert the bounds to image tokens.

With the Hopper kernel candidate, the four-H200 production run saved the first
five checkpoints and averaged about 97 seconds across optimizer steps 2–5.
Completing 1,250 steps in the 24-hour Train Job limit requires under 69.12 seconds
per step before accounting for startup and evaluation. Use `h200-8` to test a
higher-throughput single-node configuration with the same global batch.
See the [performance experiment log](solution/rsi_loop/reports/performance.md) for the baseline,
single-variable comparisons, and measurement criteria.

`dataset1.py --show-settings --train-profile h200-4` prints the configuration.
Before each submission, record a fresh single-node GPU availability snapshot
(`observed_at`, `provider`, and `shapes` entries containing `gpu_type`, `gpus`,
`offers`, and `min_vram_mib`) for the shapes enabled in your project (`H200:8`,
`H100:8`, and `H200:4`). Keep the resulting inventory snapshot in a private
directory alongside the Job receipt for troubleshooting.

Spec generation requires an inventory taken within the last two minutes. The
default order is 8×H200, 8×H100, then 4×H200. Eligible offers report at least
130 GiB per H200 or 79 GiB per H100 on one node. The profile sets gradient
accumulation to keep the global batch at 32. The 4×H200 profile has run at
32k context and is suitable for checking the checkpoint path. Its measured
throughput puts two full epochs at risk of exceeding the 24-hour limit.
`--train-profile` checks only the requested shape against the same inventory.
Submit immediately after generating the spec because inventory can change.
`--model-download-transport http` selects Hugging Face HTTP transfer for the
pinned model. `auto` is the default.
Pass `--ablation-microbatch 1` or `--ablation-microbatch 2` to generate a
ten-optimizer-step job with a durable checkpoint per step and no validation
pass. To request two H200s for an ablation, include the `H200:2` procurement
cap in the inventory query and pass `--train-profile h200-2`.

```bash
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/dataset1.py \
  --gpu-inventory /private/path/inventory.json --model-download-transport http \
  --train-recipe 'envloop/train-sft@<digest>' \
  --revision '<run-id>' > /private/path/train.json
el job submit --type train --spec /private/path/train.json
```

Serve the selected adapter using vLLM at 32768 tokens with the model's
`chat_template.jinja` and OpenAI chat template content format. Set the
per-prompt image limit to at least 20 and use `qwen3_coder` if parsing generated
tool calls on the server. `rsi_cookbook.qwen_tool_chat` provides `render_prep`
and `completion_request` (matching `envloop_recipe.engines.data.qwen_tool_chat`),
so you can build a private replay request directly from this repository using the
original validation data:

```bash
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/dataset1.py \
  --directory /path/to/dataset1 --validation-row 16 \
  --served-model caxworld-lora --render-request /private/path/request.json
```

POST the file to vLLM's `/v1/chat/completions`. The request uses original PNGs
and explicit image processor bounds. Use the same request with the Base
model's serving alias to compare outputs. Screenshots can exceed the managed
public endpoint's JSON size limit when sent inline, so send the replay request
to vLLM from its private network. This replays a recorded action. Use real
OSUniverse and VisualWebArena task success for cross-benchmark evaluation.

## Demo

Train Qwen3.8-27B on the screenshot and action traces in CaxWorld v4 Demo. The
workflow evaluates the base model, trains a LoRA adapter with Swift, then
evaluates that adapter with the same vLLM Recipe and held-out cases.

## Original tool trajectories

Use `--prepare-native` to verify the source archive and prepare all 120 records
from `mdist_C/train_s0/B.jsonl`, including the example without a screenshot.
The conversion keeps the original system prompt, tool definitions, calls and
results, including all screenshot positions. It stores the original PNG bytes
once per digest and leaves `norm1000` action labels intact. The demo still
contains original-pixel cursor text in historical tool responses.

```bash
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/run.py --prepare-native \
  --source /path/to/bundle.tar --output outputs/caxworld-native-data
```

For a training run, pass `--native-train-recipe envloop/train-sft@<digest>` in
place of `--prepare-native`, select the environment, provide `--confirm-paid`,
and choose a fresh output directory. Use a published Recipe revision with
`swift_tool_traces` support. The default `--native-max-length` is 65536. Swift
fails on oversized processed sequences. CPU preparation reports the source
token counts. The pinned model processor determines the actual visual and
text token count and may resize images internally. Training uses the model’s
`qwen3_8` Swift template with loss on the final assistant turn. The run records
the Checkpoint, logs step loss, and leaves external quality evaluation pending.

### External evaluation

Compare the same pinned Base and LoRA on [ScreenSpot-Pro](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding)
for point accuracy. Start two inference Jobs using the same Recipe, decoding
and model revision, with the Checkpoint attached to the LoRA Job. Run the
paired comparison using the same frozen English positive annotation list and
the original screenshot files for both models. Record its annotation SHA-256
and per-image SHA-256. Use projects and Jobs covered by your inference budget.

```bash
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/grounding.py --confirm-paid \
  --annotations /path/to/frozen-cases.json --images /path/to/screenshots \
  --base-job "$BASE_JOB" --base-model "$BASE_SERVED_NAME" \
  --lora-job "$LORA_JOB" --lora-model "$LORA_SERVED_NAME" \
  --output outputs/screenspot-pro-paired.jsonl
```

The scorer accepts a coordinate array or a `cu` click tool call. It maps a
point back to the original resolution with `(x * width / 1000, y * height / 1000)`.
For a 1080×720 image, `(900, 900)` maps to `(972, 648)`. It reports invalid
responses separately and scores whether the point falls inside the target box.

Use [OSWorld](https://github.com/xlang-ai/OSWorld) for the end-to-end comparison.
Pin the same tasks, VM, agent wrapper, tools, step limit and decoding for both
models. Convert normalized coordinates to the current screenshot’s dimensions
at the tool boundary and clamp emitted integer pixel indices to image bounds.
Evaluate with the benchmark’s final-state scorer. Use task success as the
release metric and step loss as a training diagnostic.

## Run

Use Python 3.12 or later and a project with access to a ready copy of your
pinned CaxWorld Dataset (`RSI_CAXWORLD_SOURCE_URI`, with matching
`RSI_CAXWORLD_SOURCE_MANIFEST_SHA256` and `RSI_CAXWORLD_SOURCE_ARCHIVE_SHA256`).
The example verifies the Dataset manifest and archive hashes. It publishes a
private training Dataset and a private Checkpoint in the selected project. Keep
the raw data and run outputs in private storage.

```bash
python -m pip install 'envloop-cli[asset,chat]==2.4.2' 'Pillow==13.0.0'
export ENVLOOP_PROD_BASE_URL=https://api.envloop.ai
export ENVLOOP_PROD_WORKSPACE_ID='<workspace-id>'
export ENVLOOP_PROD_PROJECT_ID='<project-id>'
# Set ENVLOOP_PROD_API_KEY from your secret store before running.
# Or use --env active (or omit ENVLOOP_PROD_*) to reuse generic ENVLOOP_* credentials.
python tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/run.py \
  --env prod --output outputs/caxworld-swift-27b-prod --confirm-paid
```

Use `--source /path/to/bundle.tar` if you already have the verified archive.
The command starts three Jobs sequentially, each using one H200. The
default $44 allocation gives Train a $22 platform budget and Base and LoRA
each an $11 observed stop threshold. The training deadline is 90 minutes
including startup and checkpoint publication. The report records settled
usage and resource release for each submitted Job.

To reuse Base results, pass `--reuse-base` with the previous run's output
directory and choose a new `--output`. The script checks each previous Base
Job, project, model, release status, and every saved answer. If the original
Base Job stopped partway through, a new Job evaluates the remaining cases.
Both Jobs' settled costs count toward the Base threshold.

## Evaluation

- Use the original C-distribution single-action training and validation splits.
  Verify that task identities are disjoint and exclude any training screenshot
  whose exact bytes appear in validation. Select 24 validation examples per task
  using a deterministic order independent of model scores.
- Condition on task text, the latest screenshot, and four recent actions.
  Predict one JSON array of desktop tool arguments. The evaluator compares the
  prediction offline and never invokes the actions.
- Score the complete action. Pointer coordinates accept a tolerance of 2.5% of
  the original screen width or height per axis. Command and remaining
  arguments must agree. The report also includes command accuracy, strict exact
  match, and the valid JSON rate.
- Compare the same inputs and decoding settings for both models. The default
  success criterion is at least one percentage point of gain in task-macro
  action accuracy on this demo. The dataset covers two held-out tasks.

`report.json` records the source and Recipe pins, Jobs, training loss and
Checkpoint. `paired-scores.json` records scores for every case and task.
