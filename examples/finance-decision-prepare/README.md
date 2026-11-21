# Prepare finance decision data

Publish this repository's Recipe, run a quick CPU Sandbox Job, and download its
outputs. Data preparation runs on EnvLoop; your local agent coordinates it with
`el`. The example creates a private Recipe and a private Dataset, uses no GPU,
and caps the Job at USD 1. Use a project where you are allowed to run Jobs.

## 1. Configure access

Install `envloop-cli[asset]` and use Python 3.12+. Check `el recipe create --help`
and `el job submit --help` to confirm your CLI supports Recipe uploads and
Sandbox JobSpecs.

Set `ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, and
`ENVLOOP_PROJECT_ID` for your project. Keep the API key in your environment or
secret manager. Use a private `ENVLOOP_HOME` for automation.

## 2. Run with a local agent

Clone this repository and commit any Recipe edits before uploading. If you fork it,
update `source.repository` in `recipe.toml` to your fork URL and choose your own
Recipe/Dataset namespace. From the repository root:

```bash
el auth status --check --json
python examples/finance-decision-prepare/run.py --output outputs/finance-prepare
```

The script uploads the committed Recipe, pins the published Bash Runner and Recipe,
saves the exact request before submitting, waits for completion, downloads
verified Trial artifacts, checks Dataset readiness and row/base-case integrity,
and confirms resource release. It reads credentials from the environment. Set `EL` to an
absolute CLI executable if needed.

Give Codex or another local agent this instruction:

> Read examples/finance-decision-prepare/README.md. Use the configured EnvLoop
> project to run the quick data preparation example through el. Check Dataset
> readiness, 605/275/275 train/val/test rows, disjoint base cases, and Trial cleanup.
> Report the Recipe, Job, Trial and Dataset identities. Do not start training or
> inference, and do not print credentials.

## 3. Run with the platform rsi-agent

Open rsi-agent for your project and clone this repository into its workspace.
Use the same instruction above and the same script. The agent needs a compatible
`el`, Git, Python 3.12+, project-scoped credentials, and permission to publish
Recipes/Datasets and run Sandbox Jobs. Use its configured credentials; do not
copy a local `.env` or API key into chat or the repository.

Both modes submit the same preparation Job. The platform agent coordinates the
workflow; the preparation Recipe does not create another Job.

## 4. Check outputs and recover

`outputs/finance-prepare/` contains private publication, request, Job, and Trial
receipts plus downloaded artifacts. It is ignored by Git.

```bash
el job get JOB_ID --json
el job log JOB_ID --tail 100
el job result JOB_ID --json
el trial list --job-id JOB_ID --json
el trial get TRIAL_ID --json
el dataset get DATASET_URI --json
el dataset download DATASET_URI --config default --split train --output outputs/train
```

Use the Dataset URI in `dataset-receipt.json`. Require `ready`, native registration
and readiness, and the current Job tag. Validate 605 train rows, 275 validation
rows, 275 test rows, 300 focus rows, and 1,100 calibration rows. Inspect
`train_meta.json` and held-out rows for base-case overlap. Confirm the Trial has
released its execution resources.

If the script is interrupted, keep its output directory and continue the same run:

```bash
python examples/finance-decision-prepare/run.py --output outputs/finance-prepare --resume
```

Resume requires the same environment and project. It reuses the saved Job ID, or
retries the exact saved request with its original request ID if submission had
no receipt. If Recipe upload failed before a request was saved, inspect
`recipe.json` and resolve that publication first. Do not start a second run to
recover an existing Job. An existing output directory is deliberately preserved;
use a new directory only when you intend a new run. A client wait timeout does
not stop the Job: inspect it and use `el job stop JOB_ID` if it is no longer needed.
