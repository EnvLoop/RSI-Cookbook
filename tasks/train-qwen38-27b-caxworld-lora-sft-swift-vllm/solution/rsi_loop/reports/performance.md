# CaxWorld Dataset 1 training performance

2026-11-30 · Production experiments · Qwen3.8-27B Swift LoRA

## Baseline

The historical single-node 4 × H200 run with the Hopper kernel image published
its first five checkpoints. Optimizer steps 2–5 averaged about 97 s/step. The
run predates the shared resource metrics and provides a planning estimate. A
controlled GPU-count comparison requires a fresh 4 × H200 run with the same
Recipe and image as the 8-GPU run. [Historical profile and observation](../../../README.md#training-profiles)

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

Generate the table's specs with `dataset1.py --ablation-microbatch`
and the matching `--train-profile` and `--model-download-transport`.
Set `spec.params.image` to the same immutable image override for each run.
Use a distinct output revision and request ID per run. The five specs download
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
`TRAIN_RUNNER_RENTAL_BLOCKED`. The original B attempt reached the optimizer
then ended with `TRAIN_RUNNER_RESULT_INCOMPLETE` before its first checkpoint.
The first A retry ended with that same error during model resolution.
Other retries with the original 8-GPU shape failed during scheduling.
Two 4-GPU attempts were cancelled while the provider still reported a stopped
target state and the platform showed the instance launching. These attempts
are tracked separately from the ten-step timings.

The GPU inventory supported 2 × H200 as an alternative. The follow-up runs
use these settings and retain the global batch of 32.

| Run | Single-node allocation | Microbatch per GPU | Accumulation | Download | Matched comparison |
| --- | --- | ---: | ---: | --- | --- |
| A | 2 × H200 NVL | 1 | 16 | HTTP | Baseline |
| B | 4 × H200 | 1 | 8 | HTTP | B vs A estimates the impact of the allocation change |
| C | 8 × H200 | 1 | 4 | HTTP | C vs B tests scaling beyond four cards |
| D | 4 × H200 NVL | 2 | 4 | HTTP | D vs B estimates the impact of microbatch size on different H200 variants |
| E | 2 × H200 | 1 | 16 | Auto | E vs A estimates the impact of automatic model transport |

The provider identified B as `H200` and A and D as `H200 NVL`.
GPU variants and node networks can affect runtime across these allocations.
Before C was switched back to eight GPUs, the 2 × H200 NVL microbatch-2
attempt ran out of CUDA memory. Rank 1 requested 27.65 GiB with 20.19 GiB
free. The Trial produced no checkpoint and released its resources. Keep
microbatch 1 on that shape for this data and context.

### Results

Each of the five completed Jobs published durable checkpoints 1–10. Platform
readback returned a manifest digest and a positive size for each of the 50
checkpoints. The platform confirmed resource release for all five Jobs. The
checkpoint intervals use the eight consecutive pairs ending
at steps 3–10. Optimizer time and estimated TFLOPS use the available Trackio
points within the same window. The model resolution column includes setup up
to the first optimizer step. Allocation, image startup, and the first step
also contribute to submission-to-checkpoint time.

| Run | Submit → checkpoint 1 | Submit → checkpoint 10 | Model resolution → optimizer | Checkpoint interval median / p90 (s) | Optimizer median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 32:29 | 60:23 | 9:28 | 185 / 209 | 96.3 (4 samples) |
| B | 21:12 | 38:51 | 12:38 | 112.5 / 144 | 49.0 (7 samples) |
| C | 16:57 | 33:00 | 9:10 | 106 / 121 | 48.8 (8 samples) |
| D | 12:47 | 33:26 | 2:14 | 136 / 151 | 95.1 (5 samples) |
| E | 27:19 | 56:38 | 5:32 | 191 / 230 | 95.6 (7 samples) |

| Run | Sampled GPU activity mean / slowest device (%) | Peak VRAM / capacity (GiB) | Estimated TFLOPS median |
| --- | ---: | ---: | ---: |
| A | 73.9 / 55.0 | 83.1 / 140.4 | 637 (6 samples) |
| B | 83.7 / 52.7 | 65.3 / 140.4 | 1,287 (8 samples) |
| C | 92.6 / 43.0 | 60.7 / 140.4 | 1,320 (8 samples) |
| D | 88.7 / 71.4 | 139.6 / 140.4 | 810 (4 samples) |
| E | 73.2 / 49.4 | 83.2 / 140.4 | 653 (6 samples) |

SM utilization was available for both GPUs in A and E and one GPU in D.
The sampled monitor series did not report NVLink or PCIe throughput. GPU
activity and estimated TFLOPS alone cannot identify the communication or
checkpoint share of a step.

- **GPU count.** Four GPUs at microbatch 1 reduced the median checkpoint
  interval from 185 s to 112.5 s. Eight reduced it to 106 s, a further 5.8%,
  while sampled optimizer time stayed near 49 s. The platform measured 2.59
  GPU-hours for B and 4.42 GPU-hours for C. Use four GPUs when optimizing
  GPU-hours at the tested checkpoint cadence.
- **Microbatch.** D reached checkpoint 10 sooner than B because its startup
  was faster. Across steps 3–10, its checkpoint interval was 21% longer and
  its peak VRAM was 99.4% of capacity. Keep microbatch 1 for sustained 32k
  training. The H200/NVL difference limits isolation of the microbatch effect.
- **Transport.** With two GPUs and microbatch 1, `auto` reduced model
  resolution and initialization by 3 min 56 s compared with HTTP. The median
  checkpoint interval went from 185 s to 191 s. Host and cache conditions
  affect the startup result. The comparison identifies the transport setting
  requested by the Job.
- **Full-run target.** The 106 s median from the fastest completed run
  projects to 36.8 hours for 1,250 steps before startup and validation. Profile
  time outside the optimizer on the same host and record data loading,
  synchronization, and checkpoint save, upload, and registration separately.
  Retain per-step durable publication in the next comparison.

These five runs measured training performance. A separate vLLM evaluation
is needed to measure changes in held-out multimodal task success.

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

- [Dataset 1 verification, pinned inputs, and profile generation](../../dataset1.py)
- [Shared Swift and TRL resource metrics](https://github.com/EnvLoop/envloop-recipe/pull/173)
- [Console resource metrics charts](https://github.com/EnvLoop/EnvPlatform/pull/1897)
