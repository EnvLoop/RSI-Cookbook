<div align="center">

# RSI-Cookbook

<h4>🚀 Open-Source Harbor RSI Tasks, Reusable Workflows, and Local/Agent Runners Built on EnvLoop 🚀</h4>

<p>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="pyproject.toml">
    <img src="https://img.shields.io/badge/python-3.12%2B-3776AB.svg" alt="Python 3.12+">
  </a>
  <a href="dataset.toml">
    <img src="https://img.shields.io/badge/Harbor-v1.4-2ea44f.svg" alt="Harbor v1.4">
  </a>
  <a href="https://github.com/EnvLoop/RSI-Cookbook/issues">
    <img src="https://img.shields.io/github/issues/EnvLoop/RSI-Cookbook" alt="GitHub issues">
  </a>
  <a href="https://github.com/EnvLoop/RSI-Cookbook/stargazers">
    <img src="https://img.shields.io/github/stars/EnvLoop/RSI-Cookbook?style=social" alt="Repo stars">
  </a>
</p>

<p>
  <a href="#-get-started">Get Started</a> ·
  <a href="#-harbor-rsi-task-catalog">Task Catalog</a> ·
  <a href="#-repository--architecture">Architecture</a> ·
  <a href=".agents/skills/rsi-cookbook/SKILL.md">RSI-Agent Skill</a> ·
  <a href="#-citation">Citation</a>
</p>

</div>

**RSI-Cookbook** is an open-source collection of end-to-end **Recursive Self-Improvement (RSI)** tasks, reusable Python workflow utilities (`rsi_cookbook`), and SDK quickstarts built on **EnvLoop**. Every task is packaged in the standard **Harbor v1.4** task format (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`) and indexed as an `envloop.dataset/v1` environment dataset (`envloop/rsi-cookbook`).

Because heavy training, serving, benchmarking, and data-curation workloads execute on the EnvLoop platform rather than inside the orchestrator container, **RSI-Cookbook** supports **dual execution**: run tasks natively through Harbor benchmarks, or stage and verify them directly without Docker/Harbor using the lightweight `rsi-cookbook` CLI inside local workspaces and **`rsi-agent`**.

---

## 🚀 Get Started

[EnvLoop Docs](https://docs.envloop.ai) · [SDK Tutorial](tutorials/README.md) · [RSI-Agent Skill](.agents/skills/rsi-cookbook/SKILL.md) · [Collaboration Rules](AGENTS.md)

### Installation

Use **Python 3.12+** and install with `uv` (recommended) or `pip`:

```bash
# Clone repository
git clone https://github.com/EnvLoop/RSI-Cookbook.git
cd RSI-Cookbook

# Full installation (includes envloop-cli[asset] >= 2.43.0 and the `rsi-cookbook` CLI)
uv sync
# or:
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# Lightweight stdlib-only installation (for offline `rsi-cookbook list|stage|verify` inside rsi-agent workspaces)
uv pip install --no-deps --python .venv/bin/python -e .
```

### Quick Start (Local / `rsi-agent` Without Harbor)

Configure your project credentials (`ENVLOOP_BASE_URL`, `ENVLOOP_API_KEY`, `ENVLOOP_WORKSPACE_ID`, `ENVLOOP_PROJECT_ID`, or `uv run el auth login`), then run any task without Docker or Harbor:

```bash
# 1. List all tasks, compute shapes, and default budgets
rsi-cookbook list

# 2. Stage a task into a writable local or rsi-agent workspace
#    (add --blind to withhold README.md and solution/ for blind agent evaluation)
rsi-cookbook stage bench-codex-rollout-harbor --dest /tmp/work-codex

# 3. Execute the reference oracle or your agent against RSI_ENV_DIR / RSI_OUTPUT_DIR
RSI_ENV_DIR=/tmp/work-codex/environment \
RSI_OUTPUT_DIR=/tmp/work-codex/output \
  bash /tmp/work-codex/solution/solve.sh

# 4. Run the task's Harbor verifier (tests/test.sh) locally and inspect reward.json
rsi-cookbook verify bench-codex-rollout-harbor --stage-dir /tmp/work-codex
```

> **Tip for `rsi-agent` workspaces**: Live scripts that accept `--env` (`local` / `staging` / `prod`) also accept `--env active` and automatically fall back to generic `ENVLOOP_*` credentials when no `ENVLOOP_<ENV>_*` variables are set. The repository ships a built-in project skill at [`.agents/skills/rsi-cookbook/SKILL.md`](.agents/skills/rsi-cookbook/SKILL.md) (symlinked at `.claude/skills/rsi-cookbook`) so Claude Code, Codex, and Antigravity CLI pick up workflows and open-source security rules automatically.

### Python SDK Quickstart

Start with the minimal Sandbox Hello World tutorial using `envloop.Client.remote()` in [`tutorials/hello_envloop.py`](tutorials/hello_envloop.py):

```bash
uv run python tutorials/hello_envloop.py --plan
# With configured EnvLoop credentials and explicit authorization:
uv run python tutorials/hello_envloop.py
```

See [Tutorials](tutorials/README.md) for the complete walkthrough of publishing a `envloop/bash` Recipe, submitting a Sandbox Job, reading runtime logs, and verifying resource cleanup.

---

## ✨ Core Features

- **Standard Harbor v1.4 Task Format**: Self-contained `task.toml`, `instruction.md`, `environment/`, `solution/`, and separate `tests/` verifiers indexed by [`dataset.toml`](dataset.toml).
- **Dual Harbor & Non-Harbor Execution**: Run through Harbor containers for isolated benchmarking, or directly in local / `rsi-agent` workspaces via `rsi-cookbook list|stage|verify` with zero Docker-in-Docker requirement.
- **Native `rsi-agent` Developer Experience**: Built-in project skill (`.agents/skills/rsi-cookbook` & `.claude/skills/rsi-cookbook`), atomic `ENVLOOP_*` credential fallback (`--env active`), and `--blind` staging for leak-free evaluation.
- **End-to-End RSI Task Coverage**: Covers SFT data curation & LLM judging, Harbor Codex rollout & ProxyHub trajectory capture, text & multimodal Swift LoRA SFT, and 500+ TPS vLLM serving optimization loops.
- **Reproducible Offline Checks & Open-Source Hygiene**: Every task supports offline `--plan` and `solve.sh -> test.sh` oracle verification (`reward = 1`), with automated unit tests guarding against secret or internal-reference leaks.

---

## 📢 Updates

| Date | Milestone |
| :--- | :--- |
| **2026-12-16** | 🛡️ Added open-source information security iron laws and automated hygiene regression checks to the `rsi-cookbook` project skill ([PR #29](https://github.com/EnvLoop/RSI-Cookbook/pull/29)) |
| **2026-12-16** | ⚡ Added **Qwen3.8-27B 500+ TPS vLLM serving** tasks: 1×H100 no-thinking (`18.00 → 684.88 TPS`) and 4×H100 64K cold-prefix thinking (`6.09 → 599.71 min / 622.32 mean TPS`) ([PR #28](https://github.com/EnvLoop/RSI-Cookbook/pull/28)) |
| **2026-12-16** | 🧰 Added non-Harbor `rsi-cookbook list|stage|verify` CLI, relative `test.sh` paths, atomic `ENVLOOP_*` fallback, and built-in `rsi-cookbook` project skill ([PR #27](https://github.com/EnvLoop/RSI-Cookbook/pull/27)) |
| **2026-12-16** | 📦 Converted cookbook workflows into Harbor v1.4 RSI tasks and extracted shared `rsi_cookbook` utilities ([PR #26](https://github.com/EnvLoop/RSI-Cookbook/pull/26)) |

---

## 📚 Harbor RSI Task Catalog

| Task | Job Types | Compute | Highlights & Verified Results | Links |
| :--- | :--- | :--- | :--- | :--- |
| **`inference-qwen38-27b-64k-thinking-500tps-vllm`** | `inference`, `bench` | 4×H100 | 32K–60K cold-prefix (`enable_prefix_caching=false`, CSPRNG nonces) + thinking (`6.09 → 599.71 min / 622.32 mean TPS`, 20/20 quality) via TP4, FP8/FA4, Triton GDN prefill, MTP-3 | [README](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/README.md) · [`task.toml`](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/task.toml) · [Report](tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md) |
| **`inference-qwen38-27b-no-thinking-500tps-vllm`** | `inference`, `bench` | 1×H100 | Single-GPU no-thinking vLLM serving (`18.00 → 684.88 TPS`, zero quality regression) via CUDA Graphs, FP8 weights/KV, `--language-model-only`, native MTP-1 | [README](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/README.md) · [`task.toml`](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/task.toml) · [Report](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/solution/rsi_loop/reports/performance.md) |
| **`train-qwen4-35b-a3b-lora-sft-swift-vllm`** | `train`, `inference` | 2×H200 | Synthetic multimodal image-text Dataset prep, Swift LoRA SFT, Checkpoint download, and vLLM text + image serving | [README](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/README.md) · [`task.toml`](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/task.toml) |
| **`train-qwen38-27b-caxworld-lora-sft-swift-vllm`** | `train`, `inference` | 8×H200 / H100 | Desktop-action multimodal Swift LoRA SFT, multi-GPU ablation reports, and paired Base vs LoRA evaluation via vLLM | [README](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/README.md) · [`task.toml`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/task.toml) · [Report](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/rsi_loop/reports/performance.md) |
| **`train-qwen35-0-8b-lora-sft-swift`** | `train` | 1×H100 / H200 | Unified `envloop/train-sft` Swift text LoRA SFT on synthetic OpenAI records with per-step loss, Checkpoint download, and GPU release checks | [README](tasks/train-qwen35-0-8b-lora-sft-swift/README.md) · [`task.toml`](tasks/train-qwen35-0-8b-lora-sft-swift/task.toml) |
| **`bench-codex-rollout-harbor`** | `bench` | CPU | External-model Codex Bench Profile (`envloop.profile/v5`), EnvHub ProxyHub trajectory capture, Trial Artifacts verification, and per-call Record export | [README](tasks/bench-codex-rollout-harbor/README.md) · [`task.toml`](tasks/bench-codex-rollout-harbor/task.toml) |
| **`sandbox-sft-data-process`** | `sandbox`, `inference` | CPU / 1×H100 | Filters and normalizes conversation JSONL via `envloop/sft-data-process` with optional Qwen3.8-27B LLM Judge scoring | [README](tasks/sandbox-sft-data-process/README.md) · [`task.toml`](tasks/sandbox-sft-data-process/task.toml) |

---

## 🛠️ Repository & Architecture

```text
RSI-Cookbook/
├── dataset.toml                    # envloop.dataset/v1 (format = "harbor") index of tasks/
├── tasks/<slug>/                   # Self-contained Harbor v1.4 RSI tasks
│   ├── task.toml                   #   Harbor config + [rsi_loop] compute/budget metadata
│   ├── instruction.md              #   Task objective, input paths, and /output contract
│   ├── environment/                #   Digest-pinned Dockerfile, templates, synthetic fixtures
│   ├── solution/                   #   Reference solve.sh, scripts, recipes, rsi_loop/ & trajectories/
│   └── tests/                      #   Isolated separate verifier (Dockerfile, test.sh, verify.py)
├── rsi_cookbook/                   # Shared Python library & `rsi-cookbook` CLI
│   ├── cli.py                      #   ElRunner Job orchestration & atomic ENVLOOP_* resolution
│   ├── runner.py                   #   Local non-Harbor `list`, `stage`, and `verify` CLI
│   ├── datasets.py                 #   envloop.dataset/v1 builders & synthetic PNG fixtures
│   ├── trajectories.py             #   ProxyHub trajectory-to-record converter
│   ├── qwen_tool_chat.py           #   Qwen multimodal tool-chat replay rendering
│   └── verifier.py                 #   Atomic reward.json / reward-report.json helpers
├── tutorials/                      # Minimal Python SDK quickstarts (envloop.Client.remote)
├── tests/unit/                     # Unit tests, oracle loops, and security hygiene checks
└── .agents/skills/rsi-cookbook/    # Project skill for rsi-agent (linked in .claude/skills/)
```

---

## ⚙️ Development & Verification

Before opening a pull request, run the offline verification suite in an isolated task worktree:

```bash
# Strict static type checking (zero errors, zero warnings)
pyrefly check --min-severity=warn

# Unit tests (includes non-Harbor stage -> solve.sh -> verify loops for all tasks)
PYTHONPATH=. pytest -v tests/unit/

# Bytecode compile & diff whitespace check
python3 -m py_compile rsi_cookbook/*.py tutorials/*.py tasks/*/solution/*.py tasks/*/tests/*.py
git diff --check
```

> **Open-Source Security**: Never commit API keys, AK/SK, tokens, presigned URLs, `.env*` files, private endpoints, or real customer/tenant data. Follow the mandatory checklist in [`.agents/skills/rsi-cookbook/SKILL.md`](.agents/skills/rsi-cookbook/SKILL.md) and [AGENTS.md](AGENTS.md). Live GPU or billable EnvLoop Job execution requires explicit authorization.

---

## 🤝 Contribution

We welcome contributions from the community!

1. Fork the repository and create an isolated feature branch (or task worktree under `.worktree/RSI-Cookbook-<task>/`).
2. Follow the Harbor task naming and scaffold conventions in [AGENTS.md](AGENTS.md) and [task-scaffold.md](.agents/skills/rsi-cookbook/references/task-scaffold.md).
3. Update [`dataset.toml`](dataset.toml), this `README.md`, and unit tests whenever adding or renaming tasks.
4. Run `pyrefly`, `pytest`, and the pre-commit secret audit before submitting a Pull Request.
5. Report bugs or request new RSI tasks via [GitHub Issues](https://github.com/EnvLoop/RSI-Cookbook/issues).

---

## 📝 Citation

If you use RSI-Cookbook for your research, please cite it as:

```bibtex
@misc{envloop2026rsicookbook,
  title        = {RSI-Cookbook: Open-Source Harbor RSI Tasks and Workflows for EnvLoop},
  author       = {EnvLoop Team},
  year         = {2026},
  howpublished = {\url{https://github.com/EnvLoop/RSI-Cookbook}},
  note         = {Version 0.2.0}
}
```

---

## 📄 License

RSI-Cookbook is distributed under the [Apache License 2.0](LICENSE).

---

## 🙏 Acknowledgements

Built by the **EnvLoop Team** on top of the [EnvLoop](https://docs.envloop.ai) platform and the Harbor Task specification, with training and serving workflows powered by open-source ecosystems including vLLM, ms-swift, and TRL.

---

<div align="center">
Welcome community contributions! 🤝
</div>
