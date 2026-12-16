# GEMINI.md

Before starting any task, read and follow [AGENTS.md](AGENTS.md) in full. Repository collaboration rules, Harbor task structure, and naming conventions are maintained there; this file serves only as the Antigravity entry guide.

1. Read [README.md](README.md) for the current Harbor RSI task (`tasks/`), shared library (`rsi_cookbook/`), tutorial (`tutorials/`), and project skill ([`.agents/skills/rsi-cookbook/SKILL.md`](.agents/skills/rsi-cookbook/SKILL.md)) index, and follow [AGENTS.md](AGENTS.md) without duplicating rules here.
2. Perform all edits and verification inside an isolated task worktree (`.worktree/RSI-Cookbook-<task>/`) while keeping the main checkout clean, writing transient runtime outputs only to temporary directories or ignored `outputs/` paths.
3. Verify Harbor preflight compliance, `pyrefly check --min-severity=warn`, relative Markdown links, Python script compilation, offline `--plan` previews, and local `solve.sh` → `test.sh` verifier execution before submitting a PR; live platform Jobs and billable execution require explicit authorization.
