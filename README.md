<div align="center">

# RSI-Cookbook

<h4>Open-Source Harbor v1.4 RSI Tasks and Local/Agent Runners Built on EnvLoop</h4>

<p>
  <a href="https://envloop.ai"><img src="https://img.shields.io/badge/website-envloop.ai-0ea5e9.svg" alt="EnvLoop Website"></a>
  <a href="mailto:hello@envloop.ai"><img src="https://img.shields.io/badge/email-hello%40envloop.ai-6366f1.svg" alt="Contact EnvLoop"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-3776AB.svg" alt="Python 3.12+"></a>
  <a href="dataset.toml"><img src="https://img.shields.io/badge/Harbor-v1.4-2ea44f.svg" alt="Harbor v1.4"></a>
</p>

</div>

**RSI-Cookbook** is an open-source collection of Harbor v1.4 **Recursive Self-Improvement (RSI)** tasks, reusable Python utilities (`rsi_cookbook`), and SDK quickstarts on **[EnvLoop](https://envloop.ai)**. Tasks run natively via Harbor or without Docker/Harbor using the lightweight `rsi-cookbook` CLI inside local and `rsi-agent` workspaces.

> To prevent solution leakage during blind evaluation, tasks do **not** ship per-task `README.md` files; problem statements live in `instruction.md` and reference implementations/reports stay strictly inside `solution/` (withheld by `--blind`).

## Quick Start

```bash
git clone https://github.com/EnvLoop/RSI-Cookbook.git
cd RSI-Cookbook
uv sync  # or: uv pip install --no-deps -e . for stdlib-only offline runner

# List tasks
rsi-cookbook list

# Stage a task (--blind withholds solution/ for agent evaluation)
rsi-cookbook stage inference-qwen38-27b-128k-thinking-500tps-vllm --dest /tmp/work --blind

# Run oracle (non-blind) and verify locally
rsi-cookbook stage inference-qwen38-27b-128k-thinking-500tps-vllm --dest /tmp/work-oracle
RSI_ENV_DIR=/tmp/work-oracle/environment RSI_OUTPUT_DIR=/tmp/work-oracle/output \
  bash /tmp/work-oracle/solution/solve.sh
rsi-cookbook verify inference-qwen38-27b-128k-thinking-500tps-vllm --stage-dir /tmp/work-oracle
```

See [Tutorials](tutorials/README.md) for the minimal Python SDK walkthrough, [RSI-Agent Skill](.agents/skills/rsi-cookbook/SKILL.md) for agent integration, and [AGENTS.md](AGENTS.md) for contribution rules.

## Task Catalog

| Task | Job Types | Compute | Scope | Links |
| :--- | :--- | :--- | :--- | :--- |
| `inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm` | `inference`, `bench` | up to 4×H100 | 128K cold-prefix thinking vLLM serving optimization (`>= 1000` C16 TPS, SLO, stability, `$60` budget) | [instruction](tasks/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm/task.toml) |
| `inference-qwen38-27b-128k-thinking-500tps-vllm` | `inference`, `bench` | up to 4×H100 | 128K cold-prefix thinking vLLM serving optimization (`>= 500` C16 TPS, SLO, stability, `$60` budget) | [instruction](tasks/inference-qwen38-27b-128k-thinking-500tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen38-27b-128k-thinking-500tps-vllm/task.toml) |
| `inference-qwen38-27b-no-thinking-500tps-vllm` | `inference`, `bench` | 1×H100 | Single-GPU no-thinking vLLM serving optimization (`>= 500` C16 TPS, zero quality regression) | [instruction](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/instruction.md) · [`task.toml`](tasks/inference-qwen38-27b-no-thinking-500tps-vllm/task.toml) |
| `train-qwen4-35b-a3b-lora-sft-swift-vllm` | `train`, `inference` | 2×H200 | Multimodal image-text Swift LoRA SFT, Checkpoint download, and vLLM serving | [instruction](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/instruction.md) · [`task.toml`](tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/task.toml) |
| `train-qwen38-27b-caxworld-lora-sft-swift-vllm` | `train`, `inference` | 8×H200 / H100 | Desktop-action multimodal Swift LoRA SFT and paired Base vs LoRA vLLM evaluation | [instruction](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/instruction.md) · [`task.toml`](tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/task.toml) |
| `train-qwen35-0-8b-lora-sft-swift` | `train` | 1×H100 / H200 | Unified Swift text LoRA SFT with per-step loss and GPU cleanup verification | [instruction](tasks/train-qwen35-0-8b-lora-sft-swift/instruction.md) · [`task.toml`](tasks/train-qwen35-0-8b-lora-sft-swift/task.toml) |
| `bench-codex-rollout-harbor` | `bench` | CPU | External-model Codex Bench Profile, ProxyHub trajectory capture, and Record export | [instruction](tasks/bench-codex-rollout-harbor/instruction.md) · [`task.toml`](tasks/bench-codex-rollout-harbor/task.toml) |
| `sandbox-sft-data-process` | `sandbox`, `inference` | CPU / 1×H100 | SFT JSONL filtering/normalization with optional LLM Judge evaluation | [instruction](tasks/sandbox-sft-data-process/instruction.md) · [`task.toml`](tasks/sandbox-sft-data-process/task.toml) |

## Repository Layout

```text
RSI-Cookbook/
├── dataset.toml                    # envloop.dataset/v1 (format = "harbor") index
├── tasks/<slug>/                   # Harbor v1.4 tasks (task.toml, instruction.md, environment/, solution/, tests/)
├── rsi_cookbook/                   # Shared library & `rsi-cookbook` CLI (list, stage, verify)
├── tutorials/                      # Minimal Python SDK quickstarts
├── tests/unit/                     # Unit tests, oracle loops, and security hygiene checks
└── .agents/skills/rsi-cookbook/    # Built-in project skill for rsi-agent
```

## Verification

```bash
pyrefly check --min-severity=warn
PYTHONPATH=. pytest -v tests/unit/
git diff --check
```

## Contact

- **Website**: [https://envloop.ai](https://envloop.ai)
- **Email**: [hello@envloop.ai](mailto:hello@envloop.ai)

## Citation & License

Licensed under [Apache License 2.0](LICENSE).

```bibtex
@misc{envloop2026rsicookbook,
  title        = {RSI-Cookbook: Open-Source Harbor RSI Tasks and Workflows for EnvLoop},
  author       = {EnvLoop Team},
  year         = {2026},
  howpublished = {\url{https://github.com/EnvLoop/RSI-Cookbook}},
  note         = {Version 0.3.0}
}
```
