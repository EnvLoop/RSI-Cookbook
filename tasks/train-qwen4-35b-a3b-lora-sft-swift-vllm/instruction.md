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
   The separate verifier independently reads `el job metrics TRAIN_JOB_ID --json`
   from the public platform API and requires a significant training loss decrease.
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

Supply the Oracle workflow through `RSI_WORKFLOW_CONFIG` (a trusted mounted file)
or `RSI_WORKFLOW_JSON` (inline JSON), exclusively. Use Harbor's standard
`task.toml` environment declarations: `[environment.env]` for the solver,
`[solution.env]` for the reference Oracle, and `[verifier.env]` for independent
`RSI_VERIFIER_WORKFLOW_JSON`. Keep the authorized workflow free of credentials.
The execution platform must supply a project-scoped, short-lived Trial identity
through its supported credential mechanism. A Task declaration alone does not
grant API access; confirm this capability before live submission. Never put a
long-lived project Key in task sources, Dataset files or Profile environment maps.
Set `RSI_VERIFIER_ALLOW_INFERENCE=1` only for the independent verifier after
inference authorization. Use Docker with separate verification; keep credentials
out of output and command arguments.

## Deliverables

For a live run retain Train/Inference requests, submission and final/READY
receipts, the complete Checkpoint list and selected URI/manifest, and service.json
containing the Inference Job ID, public base URL and served model. Do not include
credentials or claim a quality improvement from service readiness.

Without live authorization prepare only the offline synthetic fixture in /output:
dataset.json, dataset/records.jsonl, train.job.json, inference.job.json and
report.json with mode=status="prepared". Preparation alone receives reward 0.

## Independent acceptance

The separate verifier queries the platform using its injected `ENVLOOP_*` project
identity. The caller must supply the authorized workflow through exactly one of
`RSI_VERIFIER_WORKFLOW_JSON` (JSON injected through Harbor's verifier `env`) or
`RSI_VERIFIER_WORKFLOW_CONFIG` (a trusted file mounted outside candidate
`/workspace` and output). This allows separate Harbor verification without sharing
candidate files or requiring a host path in the container. Job IDs
in the handoff locate resources; candidate receipts and local loss files do not
establish success. Reward 1 requires all of the following:

1. The public Train Job succeeded and released its resources. Its frozen Runner,
   Recipe, Dataset, configured parameters and output identity match the trusted
   workflow and run request ID.
2. The public Job metrics response contains complete, finite training
   `loss.per_step` points from one training stream. Compare the median of the
   earliest three distinct steps with the median of the latest three distinct
   steps: the loss must decrease by **at least 10% and at least 0.01**. At least six
   distinct steps are required; windows do not overlap. Unavailable, truncated,
   conflicting, foreign-Trial or non-finite metrics fail acceptance. Training
   steps must not exceed the final Checkpoint step.
3. The highest-step published Checkpoint belongs to that Train Job, has ready
   durable weights, and is the exact URI and manifest bound in the frozen
   Inference Job and handoff.
4. The public Inference Job is running and READY with matching connection details.
   A bounded image-and-text request returns a nonempty response from the served
   model, and the service remains READY after the request. This is a functionality
   check, without benchmark labels or quality scoring.

The verifier requires `RSI_VERIFIER_ALLOW_INFERENCE=1` after explicit inference
authorization. The default loss policy is shipped in `tests/loss_policy.json`;
the caller may mount a trusted policy with `RSI_VERIFIER_LOSS_POLICY` outside
candidate output and `/workspace`. Candidates cannot lower the acceptance policy
through the workflow or generated files. Configure enough training and metric
logging to produce at least six distinct recorded steps; the example uses 100
training steps. The default verifier timeout is 360 seconds.

`reward-report.json` records the checked Job IDs, Checkpoint, loss windows,
medians, absolute/relative decrease and multimodal functionality result. Missing
evidence, unauthorized verification or failed reads receive reward 0. A successful
handoff retains the service for downstream evaluation; the caller must stop it
when finished or if verification fails.
