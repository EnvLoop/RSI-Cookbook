# Tutorials

Quickstart tutorials for running your first EnvLoop workload with the Python SDK (`envloop`, installed from `envloop-cli`).

## 1. Install project dependencies

From a clean checkout of this repository, install the project dependencies (`envloop-cli[asset]>=2.43.0`) into a Python 3.12+ virtual environment:

```bash
uv sync
uv run el --version
```

(Or with `pip`: `python3.12 -m pip install -e .`.)

## 2. Configure project credentials

Authenticate once with your browser or configure a project-scoped API key:

```bash
uv run el auth login
uv run el auth status --check
```

For non-interactive environments, export `ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, and `ENVLOOP_PROJECT_ID` (optionally with an isolated `chmod 700` `ENVLOOP_HOME`).

## 3. Run `hello_envloop.py`

Preview the canonical `envloop.job/v2` Sandbox request offline without calling the API or reserving budget:

```bash
uv run python tutorials/hello_envloop.py --plan
```

Submit the Sandbox Hello World Job through `envloop.Client.remote()`, wait for completion and confirmed resource cleanup, and echo the captured runtime output:

```bash
uv run python tutorials/hello_envloop.py
uv run python tutorials/hello_envloop.py --message "Hello from my first EnvLoop Sandbox!"
```

By default, [`hello_envloop.py`](hello_envloop.py) checks whether the minimal v3 Recipe in [`sandbox_hello_world/`](sandbox_hello_world/recipe.toml) (`cookbook/sandbox-hello-world`, hosted by `envloop/bash`) is already published in your project; if absent, it publishes the committed Recipe revision automatically via `client.recipes.create(...)`, resolves and submits the Sandbox Job via `client.jobs.submit_spec(...)`, waits for `cleanup=True`, and prints the echoed message from `client.jobs.logs(..., source="runtime")`.

## 4. Run `tinker_sft_quickstart.py` or `tinker_sft_quickstart.ipynb` (Tinker-Compatible SFT Quickstart)

[`tinker_sft_quickstart.py`](tinker_sft_quickstart.py) (CLI script) and [`tinker_sft_quickstart.ipynb`](tinker_sft_quickstart.ipynb) (interactive Jupyter notebook) implement the **EnvLoop Tinker-compatible Supervised Fine-Tuning (SFT) Quickstart** (English → Pig Latin LoRA SFT) using the public EnvLoop Python SDK (`from envloop import Client` and `from envloop.tinker import types`) via `client.tinker.service_client(...)`.

Preview the examples, hyperparameters, and backend routing offline (no API calls, no budget spent, and no `[train]` extra required):

```bash
uv run python tutorials/tinker_sft_quickstart.py --plan
uv run python tutorials/tinker_sft_quickstart.py --plan --backend both
```

For live interactive Tinker-compatible training runs, install the optional `[train]` extra (`envloop-cli[train]`):

```bash
pip install "envloop-cli[train]"
```

### Interactive Jupyter Notebook

Install the optional `[notebook]` extra (`jupyterlab` + `ipykernel`) and launch JupyterLab (or open [`tinker_sft_quickstart.ipynb`](tinker_sft_quickstart.ipynb) directly in VS Code / Cursor / Antigravity IDE and select the Python environment with `envloop-cli[train]` installed):

```bash
uv sync --extra notebook          # or: pip install -e ".[notebook]"
uv run --extra notebook jupyter lab tutorials/tinker_sft_quickstart.ipynb
```

### CLI Script

Run against EnvLoop's self-hosted Tinker-compatible worker backend (`envloop_tinker`) or the external Tinker-compatible passthrough backend (`native_tinker`, default):

```bash
# Self-hosted envloop_tinker backend (auto-selects envloop/tiny-gpt2 or first supported model)
python tutorials/tinker_sft_quickstart.py --backend envloop_tinker --steps 3

# External Tinker-compatible passthrough backend (default; auto-selects a small ungated Qwen model from server capabilities)
python tutorials/tinker_sft_quickstart.py --backend native_tinker

# Run both backends sequentially and write a sanitized JSON receipt under ignored outputs/
python tutorials/tinker_sft_quickstart.py --backend both --steps 3 --output outputs/tinker_sft_receipt.json
```

During each live run, the script opens a managed Train Job via `client.tinker.service_client(...)`, formats the Pig Latin examples into shifted next-token `types.Datum` objects (prompt weights `0.0`, completion weights `1.0`), runs `forward_backward(..., "cross_entropy")` and `optim_step(types.AdamParams(...))` while logging per-step finite loss, snapshots sampler weights with `save_weights_for_sampler(...)`, samples `"English: coffee break\nPig Latin:"`, closes cleanly on context-manager exit, and verifies terminal Job status with `cleanup_confirmed=True`.
