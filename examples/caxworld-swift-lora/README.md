# CaxWorld desktop-action SFT with Swift LoRA

Train Qwen3.8-27B on the screenshot and action traces in CaxWorld v4 Demo. The
workflow evaluates the base model, trains a LoRA adapter with Swift, then
evaluates that adapter with the same vLLM Recipe and held-out cases.

## Run

Use Python 3.12 or later and a project with access to a ready copy of the
pinned `zlz/caxworld-sft-v4-demo@v1` Dataset. The example verifies the Dataset
manifest and archive hashes. It publishes a private training Dataset and a
private Checkpoint in the selected project. Keep the raw data and run outputs
in private storage.

```bash
python -m pip install 'envloop-cli[asset,chat]==2.4.2' 'Pillow==13.0.0'
export ENVLOOP_PROD_BASE_URL=https://api.envloop.ai
export ENVLOOP_PROD_WORKSPACE_ID='<workspace-id>'
export ENVLOOP_PROD_PROJECT_ID='<project-id>'
# Set ENVLOOP_PROD_API_KEY from your secret store before running.
python examples/caxworld-swift-lora/run.py \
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
