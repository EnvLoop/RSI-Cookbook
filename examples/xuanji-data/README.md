# Xuanji text tool-trajectory LoRA

Train Qwen3.8-27B for five passes over one Xuanji v3 track. Start with the
original actions. Select the decision-explanation track separately to study
the effect of its extra assistant text. Each track represents the same 106
steps as `train/records.jsonl` and the corresponding `train/messages.jsonl` view.

The Generic SFT Recipe reads `records.jsonl` and renders `prompt`, `completion`
and `tools` using the pinned Qwen template. The label mask covers the supplied
history, tool responses and trailing separator. Training supervises the final
assistant content and tool call. All examples have an empty `images` array.

| Track | Median tokens | P95 tokens | Maximum tokens |
|---|---:|---:|---:|
| Original | 50,553 | 85,398 | 92,580 |
| Decision explanations | 50,612 | 85,485 | 92,729 |

Counts include the prompt, final completion and separator, with the tokenizer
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
offers using the CaxWorld inventory procedure linked below. The planner uses
4 or 8 H200s and calculates epoch boundaries from the distributed dataloader.
The sampler pads an incomplete last global batch. The Recipe publishes the
final checkpoint. Set `save_steps=1` to publish each step.

```bash
python plan.py --dataset "$DATASET_URI" --manifest-sha256 "$DATASET_SHA256" \
  --recipe "$SFT_RECIPE" --runner "$BASH_RUNNER" --inventory "$GPU_INVENTORY" \
  --output-model "$OUTPUT_MODEL" --output-revision "$RUN_REVISION" > request.json
el job resolve --spec request.json --json > resolved.json
el job submit --type train --spec request.json --request-id "$REQUEST_ID" --json > submitted.json
```

Check resolved source pins and GPU resources before submitting. Track execution
with `el job log JOB_ID --follow` and `el job metrics JOB_ID --follow`. Compare
the mean finite training loss in the first and fifth epochs, verify the final
checkpoint and confirm resource release. Both tracks contain train only,
so this experiment measures fit to the training trajectories.

[CaxWorld inventory procedure](../caxworld-swift-lora/README.md) ·
[CaxWorld performance notes](../caxworld-swift-lora/performance.md)
