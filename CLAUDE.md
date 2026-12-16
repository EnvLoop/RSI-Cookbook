# CLAUDE.md

@AGENTS.md

1. Repository collaboration rules, Harbor task conventions for `tasks/` and [`dataset.toml`](dataset.toml), and Python package conventions for `rsi_cookbook/` and `tutorials/` are maintained in [AGENTS.md](AGENTS.md); the task and tutorial index lives in [README.md](README.md), and the project skill lives in [`.agents/skills/rsi-cookbook/SKILL.md`](.agents/skills/rsi-cookbook/SKILL.md) (symlinked at `.claude/skills/rsi-cookbook`). Do not duplicate rules here.
2. Work in an isolated task worktree (`.worktree/RSI-Cookbook-<task>/`), keep reference solutions, trajectories, and RSI-Loop reports/results under `tasks/<slug>/solution/`, and update [README.md](README.md), [`dataset.toml`](dataset.toml), task `README.md` command examples, and script paths together whenever paths change.
3. Validate Harbor task structure and preflight checks, `pyrefly check --min-severity=warn`, relative Markdown links, Python script compilation, offline `--plan` previews, and local `solve.sh` → `test.sh` verifier execution before opening or updating a PR; live platform Jobs and billable execution require explicit authorization and honest verification reporting.
