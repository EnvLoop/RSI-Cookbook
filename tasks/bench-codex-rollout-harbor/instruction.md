# Harbor Codex Rollout & Trajectory Capture

## Objective

Prepare a secret-free `envloop.profile/v5` external-model Codex Bench Profile and a pinned `envloop.job/v2` Bench Job request using the template under `/workspace/environment/settings.example.toml` (or `environment/settings.example.toml` in a local checkout). When authorized with live EnvLoop credentials, submit the Bench Job with ProxyHub enabled, verify Trial Artifacts and automatic trajectory publication, and optionally export per-call Record Dataset rows.

## Inputs & Environment Specs

- `/workspace/environment/settings.example.toml`: Canonical configuration fields for pinning `envloop/harbor@<40-hex-commit>`, `profile_name`, `profile_version`, `agent_version`, `agent_reasoning_effort`, `model_name`, `model_base_url`, `dataset_uri`, `dataset_split`, CPU/memory/storage resources, and `max_cost_usd`.
- Do **not** embed plaintext API keys in `profile.json`, `request.json`, or `report.json`; model credentials are bound separately via `secret_params = ["model_api_key"]`.

## Required Deliverables in `/output`

1. `/output/profile.json`: Valid `envloop.profile/v5` (`type = "bench"`), pinning a 40-hex `envloop/harbor` Runner commit, `agent_name = "codex"`, `model_protocol = "openai-responses"`, `proxyhub = true`, `publish_dataset = true`, and `secret_params = ["model_api_key"]`.
2. `/output/request.json`: Valid `envloop.job/v2` Bench submission envelope (`{request_id, spec}`) pinning `<profile_name>@<profile_version>`, an explicit `<dataset_uri>` (never `@latest`), `cpus`, `memory_mb`, `storage_mb`, and a finite positive `budget.max_cost_usd`.
3. `/output/report.json`: Execution summary recording `task`, `mode` (`"prepared"` or `"executed"`), `status` (`"succeeded"`), and optional live `job_id`, `trial_id`, and `trajectory_ref` receipts when live rollout execution is enabled.
