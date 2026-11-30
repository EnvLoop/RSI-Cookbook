# CaxWorld Dataset 1 training performance

2026-11-30 · Production experiments · Qwen3.8-27B Swift LoRA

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

The five production runs use the same original Dataset 1 training split,
base-model revision, seed, Recipe, Bash Runner and image. They use the Qwen3.8
target-only tool-call mask, 32,768-token context, BF16, pixel bounds of
65,536–1,048,576, Swift FSDP2 with activation checkpointing, LoRA rank 16 and
alpha 32, and a global batch of 32. Each run uses a 10-step cosine schedule
with 5% warmup and publishes one durable checkpoint per optimizer step.
The specs omit the optional eval split so the complete training loop can
be timed without a validation pass at step 10. Assess model quality separately
using a matched base-versus-checkpoint vLLM evaluation.

| Run | Single-node allocation | Microbatch per GPU | Accumulation | Model download | Comparison |
| --- | --- | ---: | ---: | --- | --- |
| A | 8 × H200 | 1 | 4 | HTTP | Baseline |
| B | 4 × H200 | 1 | 8 | HTTP | B vs A measures the effect of rank count at microbatch 1 |
| C | 8 × H200 | 2 | 2 | HTTP | C vs A measures the effect of microbatch size at eight GPUs |
| D | 4 × H200 | 2 | 4 | HTTP | D vs B measures the effect of microbatch size at four GPUs |
| E | 8 × H200 | 1 | 4 | Auto | E vs A measures model startup with automatic transport |

Apply the table to the `h200-8` and `h200-4` specs from `dataset1.py`.
Set `max_steps=10`, `swift_eval_steps=0`, `save_steps=1`, `max_retries=0`
and `timeout_seconds=5400`, omit `inputs.eval_dataset`, and use a distinct
output revision and request ID per run. The five specs download at least
6.33 GB of training split files in total for five single downloads of the
1,266,210,699-byte split. Retries can add traffic. Check live inventory
before each submission and retain the observation with the private receipt.

Different interconnects, CPU hosts and cache states can affect these
comparisons. Compare optimizer time after warmup and durable checkpoint timing
on steps 3–10, and report allocation and startup independently. Monitor
per-device VRAM for both microbatch-2 runs. The 10-step measurements cover the
batches in this run, and the same memory headroom should be checked across
longer sequences before a full training run.

## Ten-Step Run Notes

The first attempts for A, C, D and E stopped during scheduling with
`TRAIN_RUNNER_RENTAL_BLOCKED`. The platform confirmed resource release for
each attempt. The original B trial started on 4 × H200. A and D were
resubmitted after refreshing GPU inventory. Scheduling failures are excluded
from the training timing comparison and recorded as separate attempts.

## Earlier 1,250-Step Run

The earlier production run used single-node 8 × H200 with microbatch 1 and
accumulation 4. Live inventory showed four eligible 8 × H200 offers, six
4 × H200 offers, and zero 8 × H100 offers at submission. The run uses the
metrics-enabled SFT Recipe and the previously exercised Hopper image. It starts
from the pinned base model because the target project had no accessible
Checkpoint. The Trial reached the running state 9 min 50 s after submission,
then took another 9 min 29 s to reach the optimizer. The first checkpoint was
visible in the platform after 22 min 8 s. Save the submitted spec, inventory
timestamp, Job and Trial IDs, and metric exports with the project’s private
run evidence.

| Step | Optimizer step (s) | Interval between published checkpoints (s) | Estimated training TFLOPS |
| --- | ---: | ---: | ---: |
| 1 | 135.8 | Startup | 462 |
| 2 | 59.1 | 88 | 1,100 |
| 3 | 44.2 | 72 | 1,358 |
| 4 | 66.1 | 95 | 997 |

The run ended when the ten-step comparisons started. The platform retained
14 durable checkpoints and confirmed resource cleanup. The median durable
checkpoint interval on steps 3–14 was 80 s. At that cadence, 1,250 steps would
take about 27.8 hours before startup and validation.

The highest sampled per-device VRAM was 60.7 of 140.4 GiB (43.2%). The
platform returned per-device GPU utilization and VRAM series. SM activity and
NVLink or PCIe throughput were unavailable in this sample. Look at the peak
VRAM on representative long sequences before testing microbatch 2.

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
