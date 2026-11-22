# PCB-Bench Qwen3.8-27B VLM SFT

These Recipes package the VLM training and inference engines used by the PCB-Bench
Task 2 smoke. The engine snapshot is copied from `envloop-recipe` commit
`75f5b0cd8a17eb863c2fb32320fbcfcee99e7ec2`, which produced the staging result in
EliAgent PR 1004.

The train Recipe accepts a record Dataset with `image_base64`, `prompt`, and
`completion` fields. It publishes a worker Checkpoint after the requested LoRA
steps. The inference Recipe serves the same Qwen3.8-27B revision with one image
per prompt and accepts the published Checkpoint as an optional LoRA adapter.

Publish both directories from a committed cookbook checkout:

```bash
el recipe create --directory envloop_cookbook/recipes/pcb-vlm-sft/train \
  --revision "$(git rev-parse HEAD)" --visibility private --wait
el recipe create --directory envloop_cookbook/recipes/pcb-vlm-sft/inference \
  --revision "$(git rev-parse HEAD)" --visibility private --wait
```

The example runner reuses the Bash Runner revision from the reference staging
run and verifies its immutable manifest before submitting Jobs. A project that
does not contain that Runner must publish the matching `envloop/bash` revision
before running the example.
