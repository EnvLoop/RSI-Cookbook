"""Shared utilities for RSI-Cookbook Harbor tasks and EnvLoop workflows."""

from rsi_cookbook.cli import (
    ENVLOOP_SCOPE_FIELDS,
    SUCCEEDED_STATUSES,
    TERMINAL_STATUSES,
    ElCommandError,
    ElRunner,
    resolve_envloop_env,
    write_json_atomic,
)
from rsi_cookbook.datasets import (
    DEFAULT_REPOSITORY,
    build_record_dataset_v1,
    git_head_commit,
    make_solid_rgb_png_base64,
    validate_commit_sha,
    validate_recipe_pin,
    validate_runner_pin,
)
from rsi_cookbook.qwen_tool_chat import completion_request, render_prep
from rsi_cookbook.runner import (
    TaskSummary,
    discover_tasks,
    find_cookbook_root,
    parse_task_summary,
    resolve_task,
    stage_task,
    verify_task,
)
from rsi_cookbook.trajectories import (
    convert_proxyhub_trajectory,
    write_record_dataset_source,
)
from rsi_cookbook.verifier import load_json_object, write_verifier_outputs

__all__ = [
    "DEFAULT_REPOSITORY",
    "ENVLOOP_SCOPE_FIELDS",
    "SUCCEEDED_STATUSES",
    "TERMINAL_STATUSES",
    "ElCommandError",
    "ElRunner",
    "TaskSummary",
    "build_record_dataset_v1",
    "completion_request",
    "convert_proxyhub_trajectory",
    "discover_tasks",
    "find_cookbook_root",
    "git_head_commit",
    "load_json_object",
    "make_solid_rgb_png_base64",
    "parse_task_summary",
    "render_prep",
    "resolve_envloop_env",
    "resolve_task",
    "stage_task",
    "validate_commit_sha",
    "validate_recipe_pin",
    "validate_runner_pin",
    "verify_task",
    "write_json_atomic",
    "write_record_dataset_source",
    "write_verifier_outputs",
]
