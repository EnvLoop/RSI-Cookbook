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
