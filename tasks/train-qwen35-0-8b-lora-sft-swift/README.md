# Swift text LoRA SFT

Run four optimizer steps on Qwen3.5-0.8B with the unified `envloop/train-sft`
Recipe and `trainer = "swift"`. The example publishes a synthetic four-row
`envloop.dataset/v1` record Dataset in OpenAI conversation format, verifies the worker's
adapter download and per-step loss, and confirms GPU release in `report.json`.

Use Python 3.12+ and install `envloop-cli[asset]`. Start with the offline plan.

```sh
python tasks/train-qwen35-0-8b-lora-sft-swift/solution/run.py --plan
```

Copy `environment/assets.example.toml` and fill in the full Bash Runner commit and the
published unified SFT Recipe digest that supports ms-swift `4.7.0.dev0`. Use
the current `envloop_recipe/recipes/train/train-generic-sft` declaration from
[envloop-recipe](https://github.com/EnvLoop/envloop-recipe/tree/main/envloop_recipe/recipes/train/train-generic-sft).
The example pins a unified image built from the `EnvLoop/ms-swift` fork, with
precompiled Qwen3.5 linear-attention kernels, and a Hugging Face commit for
Qwen3.5-0.8B with its Swift chat template. This image targets Hopper GPUs;
the default is one H100, or select `--gpu-type H200`. The project needs
access to the assets and the image registry.
Run the workflow from a Git checkout so the generated Dataset can record the
commit containing the synthetic records.

Use a project-scoped API key. Local is the default: set `ENVLOOP_LOCAL_BASE_URL`,
`ENVLOOP_LOCAL_API_KEY`, `ENVLOOP_LOCAL_WORKSPACE_ID`, and
`ENVLOOP_LOCAL_PROJECT_ID`, with the public API base URL including `/api`.
For staging or prod, explicitly pass `--env staging` or `--env prod` with the matching
prefix, or pass `--env active` (or omit `ENVLOOP_<ENV>_*`) to reuse generic
`ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, and `ENVLOOP_PROJECT_ID`
directly (for example inside an `rsi-agent` workspace). Start the selected services
separately; the example uses the configured environment and does not start services or
add billing credit.

Check access and pinned asset readiness before submitting a Job.

```sh
python tasks/train-qwen35-0-8b-lora-sft-swift/solution/run.py --env local --config /path/to/assets.toml \
  --check --output outputs/swift-preflight
```

Run the full workflow into a fresh output directory with an explicit budget.

```sh
python tasks/train-qwen35-0-8b-lora-sft-swift/solution/run.py --env local --config /path/to/assets.toml \
  --confirm-paid --max-cost-usd 10 --output outputs/swift-sft
```

The report records the resolved assets, Job and Trial, measured loss, verified
Checkpoint URI and cleanup status. A failed release leaves the Job or request ID
in the report so it can be traced. The published Dataset and Checkpoint remain
in the configured project for inspection.
