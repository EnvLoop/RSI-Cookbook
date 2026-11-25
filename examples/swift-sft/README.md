# Swift text LoRA SFT

Run four optimizer steps on one GPU with the `envloop/train-swift-sft` Recipe.
The example publishes a synthetic four-row Dataset, verifies the worker's
adapter download and per-step loss, and confirms GPU release in `report.json`.

Use Python 3.12+ and install `envloop-cli[asset]`. Start with the offline plan.

```sh
python examples/swift-sft/run.py --plan
```

Copy `assets.example.toml` and fill in the full Bash Runner commit and the
published Swift Recipe digest that supports ms-swift `4.7.0.dev0`. The example
pins a unified image built from the `EnvLoop/ms-swift` fork and a Hugging Face
commit for Qwen2.5-0.5B-Instruct, with its Swift chat template. The project needs
access to the assets and the image registry.
Run the workflow from a Git checkout so the generated Dataset can record the
commit containing the synthetic records.

Use a project-scoped API key. For staging, set `ENVLOOP_STAGING_BASE_URL`,
`ENVLOOP_STAGING_API_KEY`, `ENVLOOP_STAGING_WORKSPACE_ID`, and
`ENVLOOP_STAGING_PROJECT_ID`. For local, use the same names with `LOCAL` and
the public API base URL including `/api`.

Check access and pinned asset readiness before submitting a Job.

```sh
python examples/swift-sft/run.py --env staging --config /path/to/assets.toml \
  --check --output outputs/swift-preflight
```

Run the full workflow into a fresh output directory with an explicit budget.

```sh
python examples/swift-sft/run.py --env staging --config /path/to/assets.toml \
  --confirm-paid --max-cost-usd 10 --output outputs/swift-sft
```

The report records the resolved assets, Job and Trial, measured loss, verified
Checkpoint URI and cleanup status. A failed release leaves the Job or request ID
in the report so it can be traced. The published Dataset and Checkpoint remain
in the configured project for inspection.
