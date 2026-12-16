# Collaboration Rules

This repository maintains practical EnvLoop user workflows and introductory tutorials built on the public `envloop` Python SDK and `el` CLI. Getting started and example listings live in [README.md](README.md); cross-repository engineering rules follow [EliAgent AGENTS](https://github.com/EnvLoop/EliAgent/blob/main/AGENTS.md), and official Recipe and engine conventions follow [envloop-recipe](https://github.com/EnvLoop/envloop-recipe). Keep long-standing repository rules here and leave task-specific parameters in each example directory.

## Getting Started on a Task

1. Verify the repository, checkout path, current branch, and `git worktree list` before editing. Perform all modifications, generation, and verification in an isolated task worktree and branch (under `.worktree/envloop-cookbook-Inference-<task>/` when inside an EliAgent workspace), leaving other checkouts untouched.
2. Interact with EnvLoop exclusively through the public `envloop` Python SDK and `el` CLI using placeholders and synthetic fixtures; never commit credentials, presigned URLs, internal deployment endpoints, real customer data, or private run receipts.

## Directory and Naming Conventions

1. Introductory SDK and CLI quickstarts live under `tutorials/`; full end-to-end model, data, and evaluation workflows live under `envloop_cookbook/`. All directory and Python module names must use lowercase letters, digits, and underscores only (valid Python identifiers via `str.isidentifier()`, with no hyphens `-` or dots `.`, writing `0.8B` as `0_8b`), and the repository root must not carry unused `src/` package scaffolding.
2. Subdirectories under `envloop_cookbook/` align with the [envloop-recipe Recipe naming convention](https://github.com/EnvLoop/envloop-recipe#recipe-命名) using the pattern `envloop_cookbook/<type>_<model>_[purpose]_<method>_<engine>` so the primary Job type, model, core method, and runtime engines are explicit.
3. `<type>` matches the primary Job type (`train`, `inference`, `bench`, or `sandbox`); combined training-and-inference workflows use `train` as the primary prefix and list both training and inference engines in the engine segment.
4. `<model>` keeps the model family and parameter scale for fixed-backbone workflows (such as `qwen35_0_8b`, `qwen38_27b`, or `qwen4_35b_a3b`); evaluation or data-processing workflows without a fixed open-weight backbone omit the model segment and name the solver or task instead (such as `codex`).
5. `[purpose]` adds a concise domain or benchmark qualifier (such as `caxworld`) only when needed to distinguish workflows that share the same model and method, and is omitted for general examples.
6. `<method>` names the core algorithm or workflow method (such as `lora_sft`, `qlora_sft`, `sft`, `grpo`, `rollout`, or `sft_data_process`).
7. `<engine>` names the actual training, inference, or evaluation engine (such as `swift`, `trl`, `unsloth`, `vllm`, or `harbor`), concatenating engines in execution order for combined workflows (such as `swift_vllm`); `python` is an implementation language rather than an engine so plain Python data processing omits a `_python` suffix (such as `sandbox_sft_data_process`), and GPU card types belong to resource configuration rather than directory names.
8. Published platform ANS references inside scripts and documentation (such as `envloop/bash`, `envloop/sft-data-process`, `envloop/train-qwen4-35b-a3b-lora-sft-swift`, or `envloop/inference-qwen4-35b-a3b-vllm`) must keep their exact published URIs and hyphenated names regardless of local underscore directory names.
9. When adding, renaming, or removing any tutorial or cookbook directory, update the root [README.md](README.md) index, command paths in subdirectory `README.md` files, and any repository-relative paths inside scripts (such as `git show <commit>:<path>`) in the same change.

## Development and Verification

1. Write runtime outputs only to ignored `outputs/` directories or temporary paths, never into tracked source directories.
2. Keep Python dependencies in [pyproject.toml](pyproject.toml) aligned with the latest verified stable `envloop-cli` release without performing unrequested bulk upgrades.
3. Before committing, verify that directory names satisfy lowercase underscore identifier rules, all local relative Markdown links resolve to existing files, modified Python scripts pass syntax compilation, static checks, and offline `--plan` previews, and `git diff --check` reports no whitespace errors.
4. GPU allocation, model downloads, live Job submissions, and billable execution require explicit per-task authorization; passing offline script or documentation checks does not substitute for live platform verification.
5. After reviewing the diff, commit, push the task branch, and open or update a pull request (without AI attribution trailers or history rewrites), recording actual changes, verification evidence, and unexecuted checks accurately.
