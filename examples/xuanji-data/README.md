# Xuanji text tool-trajectory LoRA

Train Qwen3.8-27B for five passes over one Xuanji track. Start with the
original actions. Select the decision-explanation track separately to study
the effect of its extra assistant text. Use `v6` for the 32K run with all 106
trajectory steps, or `v5` for the filtered 27-step track.

The Generic SFT Recipe reads `records.jsonl` and renders `prompt`, `completion`
and `tools` using the pinned Qwen template. The label mask covers the supplied
history, tool responses and trailing separator. Training supervises the final
assistant content and tool call. All examples have an empty `images` array.

| Track | Median tokens | P95 tokens | Maximum tokens |
|---|---:|---:|---:|
| Original | 50,553 | 85,398 | 92,580 |
| Decision explanations | 50,612 | 85,485 | 92,729 |

The table describes v3. Counts include the prompt, final completion and separator, with the tokenizer
revision pinned in `plan.py`. The 98,304-token limit covers both tracks. For
27B BF16, frozen weights total about 50 GiB before sharding. At the longest
record, the 64 layers of 5,120-wide BF16 activations would take roughly 57 GiB
per rank if one hidden tensor is retained per layer. FSDP and activation
checkpointing leave room on H200 for layer gathers and optimizer temporaries.
Keep one example per GPU. Swift limits the LM head to supervised positions on
the supported Qwen model. Check peak VRAM on initial steps before extrapolating.

Use a private `record` Dataset with `default/train` and a pinned Generic SFT
Recipe that supports native Qwen text tool records. Verify that the Dataset
and Runner are ready in the selected project. Collect fresh single-node GPU
offers using `../caxworld-swift-lora/gpu_inventory.py --xuanji` with the
deployment's SkyPilot server Python and the policy JSON described below.

For `v5` and `v6`, the single-node selection order is 8×H100 NVL, 4×H200,
then 8×H200. NVL requires at least 92 GiB per GPU for H100. Both H200
profiles require at least 130 GiB per GPU.
Use the `H100` family and its `H100:8` cap in the inventory policy. The
inventory script emits the exact `H100-NVL` key once the target environment
has deployed H100 NVL support in JobMaster and SkyPilot. Keep the `H200`
family and both `H200:4` and `H200:8` caps in the inventory policy. The 96K
`v3` and `v4` tracks use the 4×H200 and 8×H200 profiles in that order.

All 32K profiles use a microbatch of one and global batch of eight.
The 4×H200 profile uses gradient accumulation of two. The 8-GPU profiles
use gradient accumulation of one. Swift drops samples
that cannot be divided across ranks. This gives five rounds of 3 optimizer
steps for `v5` and 13 for `v6`. The Recipe publishes every step for `v6`
and the final checkpoint for `v5`. Confirm VRAM headroom and the published
checkpoint on the first steps of a new hardware profile.

```bash
python ../caxworld-swift-lora/gpu_inventory.py --xuanji "$TRAIN_POLICY_JSON" > "$GPU_INVENTORY"
python plan.py --dataset "$DATASET_URI" --manifest-sha256 "$DATASET_SHA256" \
  --recipe "$SFT_RECIPE" --runner "$BASH_RUNNER" --inventory "$GPU_INVENTORY" \
  --output-model "$OUTPUT_MODEL" --output-revision "$RUN_REVISION" > request.json
el job resolve --spec request.json --json > resolved.json
el job submit --type train --spec request.json --request-id "$REQUEST_ID" --json > submitted.json
```

Check resolved source pins and GPU resources before submitting. If the
selected shape runs out of capacity after submission, confirm that the Job
has ended and released its resources. Refresh inventory, pass
`--train-profile H200:8` to `plan.py` to select the fallback explicitly,
and generate a new request with a new request ID and output revision.
Track execution
with `el job log JOB_ID --follow` and `el job metrics JOB_ID --follow`. Compare
the mean finite training loss in the first and fifth epochs, verify the final
checkpoint and confirm resource release. Both tracks contain train only,
so this experiment measures fit to the training trajectories.

[CaxWorld inventory procedure](../caxworld-swift-lora/README.md) ·
[CaxWorld performance notes](../caxworld-swift-lora/performance.md)
