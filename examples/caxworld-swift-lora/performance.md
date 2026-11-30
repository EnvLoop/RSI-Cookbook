# CaxWorld Dataset 1 training performance

2026-11-30 · Production trial in progress · Qwen3.8-27B Swift LoRA

## Baseline

The historical single-node 4 × H200 run with the Hopper kernel image published
its first five checkpoints. Optimizer steps 2–5 averaged about 97 s/step. The
run predates the shared resource metrics and provides a planning estimate. A
controlled GPU-count comparison requires a fresh 4 × H200 run with the same
Recipe and image as the 8-GPU run. [Historical profile and observation](README.md#training-profiles)

A separate eight-step 4 × H200 run with the earlier live-publish Recipe had a
median of about 214 s between the first seven `checkpoint_published` events.
That interval includes compute, saving, and publication. The duration makes
checkpoint delivery a priority in the 8-GPU run alongside compute throughput.

## Target

Fit 1,250 optimizer steps in a 24-hour Job while preserving the training data,
context, and checkpoint cadence. The raw ceiling is 69.12 s/step. Subtract
allocation, setup, and validation time before computing the usable step budget.
Measure the time from Job submission to a readable checkpoint and the steady
rate of readable checkpoints. Use GPU counters to explain changes in speed.

## Controlled comparisons

Use the same pinned Dataset 1 splits, base-model revision, seed, Recipe, Bash
Runner, image, and GPU interconnect class where available. Keep the original
samples and tool-call masking, 32,768-token context, BF16, pixel bounds of
65,536–1,048,576, Swift FSDP2 with activation checkpointing, LoRA rank 16 and
alpha 32, a global batch of 32, validation every 125 steps, and one durable
checkpoint per optimizer step. Use the same 1,250-step schedule in short pilots
so that learning rate warmup and decay are comparable. Record the actual node
topology, per-rank VRAM capacity, and transport for each run.

| Comparison | Single-node configuration | Question | Status |
| --- | --- | --- | --- |
| Historical reference | 4 × H200, microbatch 1, accumulation 8 | Approximate wall time with the previous Recipe | About 97 s/step over steps 2–5 |
| GPU count control | 4 × H200, microbatch 1, accumulation 8 | Establish the same-version baseline | Planned |
| GPU count variant | 8 × H200, microbatch 1, accumulation 4 | Does doubling the ranks reduce time to publish each step enough to fit 24 hours? | Submitted |
| Microbatch variant | 8 × H200, microbatch 2, accumulation 2 | Does a larger per-rank batch increase throughput with enough peak VRAM headroom? | Planned after measuring the microbatch-1 run |
| Model download variant | Same GPU shape, explicit HTTP versus automatic transport | Does transport cut cold-start wall time? | Planned with comparable cache and network conditions |

Keep GPU count and interconnect fixed for the microbatch comparison. Before
trying microbatch 2, measure per-rank peak allocated and reserved VRAM across
representative long-context batches. Count allocation, input and model transfer,
initialization, and checkpoint publication separately so a slower network or
checkpoint writer cannot be mistaken for a slower training step. Treat a
different GPU interconnect or cache state as a confounder and record it.

## Production run and results

The current production run uses single-node 8 × H200 with microbatch 1 and
accumulation 4. Live inventory showed four eligible 8 × H200 offers, six
4 × H200 offers, and zero 8 × H100 offers at submission. The run uses the
metrics-enabled SFT Recipe and the previously exercised Hopper image. It starts
from the pinned base model because the target project had no accessible
Checkpoint. The Trial reached the running state about 9 min 50 s after
submission. Model preparation was still in progress at the first follow-up.
Save the submitted spec, inventory timestamp, Job and Trial IDs, and metric
exports with the project’s private run evidence.

1. Report wall time to a readable first checkpoint and the median and p90 of
   consecutive checkpoint intervals after startup. Record the sample count and
   retain validation steps as a separate timing row. Compare matched step ranges
   and report tokens/s using the same token counter across variants.
2. Record per-rank GPU and SM activity, peak allocated and reserved VRAM, VRAM
   capacity, estimated training TFLOPS, and NVLink or PCIe throughput where the
   hardware exposes them. Report the slowest rank alongside the average.
3. Calculate GPU-hours per completed step and projected end-to-end wall time.
   Use checkpoint publish durations and communication counters to explain any
   gap between compute throughput and delivered checkpoints. If publication
   dominates, measure save, upload, and registration separately. Compare any
   publication optimization at the same one-checkpoint-per-step cadence.
4. Evaluate selected checkpoints and the base model through vLLM with the
   matched multimodal processor settings. Report held-out task success on
   OSUniverse and VisualWebArena before claiming a quality improvement.

## Sources

- [Dataset 1 verification, pinned inputs, and profile generation](dataset1.py)
- [Shared Swift and TRL resource metrics](https://github.com/EnvLoop/envloop-recipe/pull/173)
- [Console resource metrics charts](https://github.com/EnvLoop/EnvPlatform/pull/1897)
