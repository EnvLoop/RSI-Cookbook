# Qwen4-35B-A3B multimodal LoRA training to inference

## Objective

This is a Harbor-formatted orchestration task. Use an externally configured EnvLoop
Dataset to train Qwen4-35B-A3B multimodal LoRA, then start a vLLM Inference Job from
**the last Checkpoint produced by that Train Job**. Deliver its Job ID, public
inference base URL and served model for separate downstream evaluation.

Dataset conversion, benchmark requests, labels, scoring and improvement Loops are
outside this task. Harbor describes this cookbook task's layout. Training records
use the selected Recipe's declared multimodal prompt/completion JSONL format;
arbitrary Harbor environment tasks are not directly training records.

## Configuration and execution

`/workspace/environment/workflow.example.json` defines Dataset URI, manifest,
config and split; pinned Bash Runner and Train/Inference Recipes; training
parameters, resources, budgets and Checkpoint output identity. The Inference
Recipe must declare `inputs.checkpoint` and support LoRA.

1. Resolve and submit the configured Train request through the public CLI.
2. Wait for successful completion and `training.cleanup_confirmed=true`.
3. Collect all Checkpoint pages for this Train Job. Select the highest training
   step and verify its producer, ready status, durable weights and manifest.
   Missing or ambiguous final output is a failure; do not substitute an older
   Checkpoint or a base-model service.
4. Bind its exact URI and manifest into `spec.inputs.checkpoint`. Resolve and
   submit one Inference Job and wait for `inference.service_status=READY`.
5. Save public connection details and hand off the service for downstream use.
   Stop and confirm release on startup failure or when the caller finishes.

Live execution requires explicit GPU/paid authorization. Use the injected project
ENVLOOP_* identity through the public CLI/SDK. Do not manage provider resources.

## Deliverables

For a live run retain Train/Inference requests, submission and final/READY
receipts, the complete Checkpoint list and selected URI/manifest, and service.json
containing the Inference Job ID, public base URL and served model. Do not include
credentials or claim a quality improvement from service readiness.

Without live authorization prepare only the offline synthetic fixture in /output:
dataset.json, dataset/records.jsonl, train.job.json, inference.job.json and
report.json with mode=status="prepared". The separate Harbor verifier checks
preparation files or live handoff receipt consistency; its file-based reward does
not independently attest GPU execution or model quality.
