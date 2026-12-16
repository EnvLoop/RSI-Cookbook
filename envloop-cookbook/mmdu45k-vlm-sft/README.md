# MMDU-45k multi-image LoRA SFT on Qwen3.8-27B

Run a Base evaluation, train a LoRA adapter on MMDU-45k, then rerun the same
multi-image evaluation with the adapter. The default target is an increase of
at least one percentage point in macro-averaged word F1.

## Inputs and setup

Use Python 3.12+, `envloop-cli`, Pillow, and an API key with
Dataset, Checkpoint, and Job access in the selected project. The source data is
licensed under CC BY-NC 4.0. [MMDU dataset](https://huggingface.co/datasets/laolao77/MMDU)

```bash
python -m pip install 'envloop-cli[asset,chat]==2.4.2' 'Pillow==13.0.0'
```

Download the four files from the pinned MMDU revision. The runner checks the
SHA-256 of each file before publishing or submitting anything.

```bash
source_dir="$PWD/outputs/mmdu-source"
revision=a57aeb8a75c9d283a94db9198737337c04156488
mkdir -p "$source_dir"
for name in mmdu-45k.json mmdu-45k_pics.zip benchmark.json mmdu_pics.zip; do
  curl --fail --location --retry 3 \
    "https://huggingface.co/datasets/laolao77/MMDU/resolve/$revision/$name" \
    --output "$source_dir/$name" || break
done
```

Set `ENVLOOP_PROD_API_KEY` in your environment, then select the project to run
in. The two inference Jobs default to one A100-80GB each and the Train Job to
one H200. The script runs the three Jobs in sequence and checks that each
releases its resources and settles its usage estimate.

```bash
export ENVLOOP_PROD_BASE_URL=https://api.envloop.ai
export ENVLOOP_PROD_WORKSPACE_ID='<workspace-id>'
export ENVLOOP_PROD_PROJECT_ID='<project-id>'
python envloop-cookbook/mmdu45k-vlm-sft/run.py \
  --env prod --source "$source_dir" --output outputs/mmdu-27b-prod \
  --confirm-paid
```

Use a new output directory for each run. It stores requests, generated
answers, per-step loss and Job receipts, and should stay private. Train Job
budget defaults to $10 out of `--max-cost-usd 20`. The script checks observed
inference cost while waiting and before each question, with a $5 stop threshold
per inference Job by default. The platform settles inference usage after cleanup.

If LoRA evaluation needs a retry after Base and Train have completed, use the
same inputs, add `--reuse-training-run outputs/mmdu-27b-prod`, and select a new
`--output` directory. The script verifies the previous Jobs and Checkpoint in
the selected project before submitting a new LoRA inference Job.
If the failed LoRA run has partial answers and its resources have been released,
add `--reuse-lora-answers` with that run's output directory. The script validates
the Checkpoint and fixed question order before continuing with the next question.
Use `--infer-gpu H200` to run inference on H200 when you need that GPU shape.

## What the workflow measures

1. From MMDU-45k, deterministically select 96 long dialogues with two to five
   images. Exclude rows with any image byte-for-byte identical to an image in
   the official Benchmark. Publish the selected records privately, with image
   bytes in their original order and the last assistant turn as the SFT target.
2. Evaluate Base on 16 questions from eight independent official Benchmark
   dialogues. Each dialogue contributes a midpoint and a last-turn question.
   Earlier turns use the reference history. Prompts carry between three and
   nine images. The context limit is 16,384 tokens. Requests near the 1 MiB
   body limit use resized images without changing their order or count.
3. Run the unified `envloop/train-sft` Recipe on `envloop/bash` with `trainer=trl`.
   Train 120 SFT steps at a constant learning rate of `0.0002`, LoRA rank 16 on
   `q_proj` and `v_proj`, and a training context limit of 10,240 tokens. Check
   the TRL completion receipt, native and public step losses, and the private
   Checkpoint published by the Trial.
4. Evaluate LoRA with the same requests, temperature zero, thinking disabled,
   and a maximum of 768 generated tokens. `paired-scores.json` records each
   question's Base score, LoRA score, and difference. Each question has equal
   weight. Word F1 compares case-insensitive word counts to the reference and
   measures lexical overlap. The official Benchmark also defines a separate
   model-judged rubric. [MMDU evaluation code](https://github.com/Liuziyu77/MMDU/tree/main/scores)

The process exits successfully when the paired score meets the configured
gain and cleanup is confirmed. `report.json` records the final status, pinned
assets, scoring summary, usage, and Checkpoint. See
[`assets.toml`](assets.toml) for the immutable Runner and Recipe references.
