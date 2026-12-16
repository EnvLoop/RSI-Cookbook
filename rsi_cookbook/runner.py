"""Local non-Harbor runner CLI (`rsi-cookbook list|stage|verify`) for RSI-Cookbook tasks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any

from rsi_cookbook.cli import write_json_atomic


@dataclass(frozen=True)
class TaskSummary:
    """Parsed metadata for one Harbor RSI task under `tasks/<slug>/`."""

    slug: str
    name: str
    version: str
    description: str
    difficulty: str
    rsi_domain: str
    taxonomy: tuple[str, ...]
    job_types: tuple[str, ...]
    runner: str
    recipes: tuple[str, ...]
    spec_templates: tuple[str, ...]
    gpus: int
    gpu_types: tuple[str, ...]
    max_cost_usd: float | None
    deadline_sec: int | None
    task_dir: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        data = asdict(self)
        data["taxonomy"] = list(self.taxonomy)
        data["job_types"] = list(self.job_types)
        data["recipes"] = list(self.recipes)
        data["spec_templates"] = list(self.spec_templates)
        data["gpu_types"] = list(self.gpu_types)
        return data


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _as_optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _is_cookbook_root(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    if (candidate / "dataset.toml").is_file() and (candidate / "tasks").is_dir():
        return True
    tasks_dir = candidate / "tasks"
    if tasks_dir.is_dir() and any(tasks_dir.glob("*/task.toml")):
        return True
    return False


def find_cookbook_root(explicit_root: Path | None = None) -> Path:
    """Locate the RSI-Cookbook checkout or downloaded Dataset root directory."""
    if explicit_root is not None:
        resolved = explicit_root.expanduser().resolve()
        if not _is_cookbook_root(resolved):
            raise FileNotFoundError(f"Not a valid RSI-Cookbook root (missing tasks/): {resolved}")
        return resolved

    env_root = os.environ.get("RSI_COOKBOOK_ROOT")
    if env_root:
        resolved = Path(env_root).expanduser().resolve()
        if not _is_cookbook_root(resolved):
            raise FileNotFoundError(f"RSI_COOKBOOK_ROOT is not a valid RSI-Cookbook root: {resolved}")
        return resolved

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if _is_cookbook_root(candidate):
            return candidate

    package_root = Path(__file__).resolve().parents[1]
    if _is_cookbook_root(package_root):
        return package_root

    raise FileNotFoundError(
        "Could not locate an RSI-Cookbook root containing tasks/. Pass --root PATH or set RSI_COOKBOOK_ROOT."
    )


def _tasks_dir_for_root(root: Path) -> Path:
    dataset_toml = root / "dataset.toml"
    if dataset_toml.is_file():
        parsed = tomllib.loads(dataset_toml.read_text(encoding="utf-8"))
        splits = parsed.get("splits")
        if isinstance(splits, dict):
            test_split = splits.get("test")
            if isinstance(test_split, dict) and isinstance(test_split.get("path"), str):
                split_dir = (root / test_split["path"]).resolve()
                if split_dir.is_dir():
                    return split_dir
    tasks_dir = (root / "tasks").resolve()
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Missing tasks directory under {root}")
    return tasks_dir


def parse_task_summary(task_dir: Path) -> TaskSummary:
    """Parse `task.toml` inside `task_dir` into a `TaskSummary`."""
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Missing task.toml in {task_dir}")
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    task_section = data.get("task") if isinstance(data.get("task"), dict) else {}
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    rsi_loop = data.get("rsi_loop") if isinstance(data.get("rsi_loop"), dict) else {}
    compute = rsi_loop.get("compute") if isinstance(rsi_loop.get("compute"), dict) else {}
    budget = rsi_loop.get("budget") if isinstance(rsi_loop.get("budget"), dict) else {}

    slug = task_dir.name
    name = task_section.get("name") if isinstance(task_section.get("name"), str) else f"envloop/{slug}"
    version = task_section.get("version") if isinstance(task_section.get("version"), str) else "0.0.0"
    description = task_section.get("description") if isinstance(task_section.get("description"), str) else ""
    difficulty = metadata.get("difficulty") if isinstance(metadata.get("difficulty"), str) else "unknown"
    rsi_domain = metadata.get("rsi_domain") if isinstance(metadata.get("rsi_domain"), str) else "unknown"
    runner = rsi_loop.get("runner") if isinstance(rsi_loop.get("runner"), str) else ""

    return TaskSummary(
        slug=slug,
        name=name,
        version=version,
        description=description,
        difficulty=difficulty,
        rsi_domain=rsi_domain,
        taxonomy=_as_str_tuple(metadata.get("taxonomy")),
        job_types=_as_str_tuple(rsi_loop.get("job_types")),
        runner=runner,
        recipes=_as_str_tuple(rsi_loop.get("recipes")),
        spec_templates=_as_str_tuple(rsi_loop.get("spec_templates")),
        gpus=_as_int(compute.get("gpus"), default=0),
        gpu_types=_as_str_tuple(compute.get("gpu_types")),
        max_cost_usd=_as_optional_float(budget.get("max_cost_usd")),
        deadline_sec=_as_optional_int(budget.get("deadline_sec")),
        task_dir=str(task_dir.resolve()),
    )


def discover_tasks(root: Path) -> list[TaskSummary]:
    """Discover and sort all Harbor tasks under `root`."""
    tasks_dir = _tasks_dir_for_root(root)
    tasks: list[TaskSummary] = []
    for entry in sorted(tasks_dir.iterdir(), key=lambda path: path.name):
        if entry.is_dir() and (entry / "task.toml").is_file():
            tasks.append(parse_task_summary(entry))
    return tasks


def resolve_task(root: Path, task_ref: str) -> TaskSummary:
    """Resolve a task by directory slug (e.g. `sandbox-sft-data-process`) or full `[task].name`."""
    normalized = task_ref.strip()
    tasks = discover_tasks(root)
    for task in tasks:
        if task.slug == normalized or task.name == normalized:
            return task
    available = ", ".join(task.slug for task in tasks)
    raise ValueError(f"Unknown task {task_ref!r}. Available tasks: {available}")


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def stage_task(
    root: Path,
    task_ref: str,
    dest: Path,
    *,
    blind: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Prepare a writable workspace copy of a task for non-Harbor execution.

    In `--blind` mode, only `task.toml`, `instruction.md`, and `environment/` are copied
    (withholding `README.md`, `solution/`, and `tests/`). In default cookbook mode,
    `README.md` and `solution/` are also copied while `tests/` stays in the source root
    and is executed via `rsi-cookbook verify`.
    """
    summary = resolve_task(root, task_ref)
    source_dir = Path(summary.task_dir)
    dest_dir = dest.expanduser().resolve()

    if dest_dir == source_dir or source_dir.is_relative_to(dest_dir):
        raise ValueError(f"Destination directory must not overlap source task directory: {dest_dir}")
    if dest_dir.exists():
        if not dest_dir.is_dir():
            raise ValueError(f"Destination exists and is not a directory: {dest_dir}")
        if any(dest_dir.iterdir()) and not force:
            raise FileExistsError(
                f"Destination directory is not empty: {dest_dir} (pass --force to overwrite)"
            )
    dest_dir.mkdir(parents=True, exist_ok=True)

    for required_file in ("task.toml", "instruction.md"):
        src_file = source_dir / required_file
        if not src_file.is_file():
            raise FileNotFoundError(f"Task {summary.slug} is missing required file: {required_file}")
        shutil.copy2(src_file, dest_dir / required_file)

    env_src = source_dir / "environment"
    if not env_src.is_dir():
        raise FileNotFoundError(f"Task {summary.slug} is missing environment/ directory")
    env_dst = dest_dir / "environment"
    _copy_tree(env_src, env_dst)

    solution_dst = dest_dir / "solution"
    readme_dst = dest_dir / "README.md"
    if blind:
        if solution_dst.exists():
            shutil.rmtree(solution_dst)
        if readme_dst.exists():
            readme_dst.unlink()
    else:
        readme_src = source_dir / "README.md"
        if readme_src.is_file():
            shutil.copy2(readme_src, readme_dst)
        solution_src = source_dir / "solution"
        if solution_src.is_dir():
            _copy_tree(solution_src, solution_dst)

    tests_dst = dest_dir / "tests"
    if tests_dst.exists():
        shutil.rmtree(tests_dst)

    output_dir = dest_dir / "output"
    verifier_log_dir = dest_dir / "logs" / "verifier"
    output_dir.mkdir(parents=True, exist_ok=True)
    verifier_log_dir.mkdir(parents=True, exist_ok=True)

    env_vars = {
        "RSI_TASK_NAME": summary.name,
        "RSI_ENV_DIR": str(env_dst),
        "RSI_OUTPUT_DIR": str(output_dir),
        "RSI_VERIFIER_LOG_DIR": str(verifier_log_dir),
    }
    receipt: dict[str, Any] = {
        "schema": "rsi-cookbook.stage/v1",
        "task": summary.name,
        "slug": summary.slug,
        "blind": blind,
        "source_root": str(root.resolve()),
        "source_task_dir": str(source_dir),
        "stage_dir": str(dest_dir),
        "instruction_path": str(dest_dir / "instruction.md"),
        "env_dir": str(env_dst),
        "output_dir": str(output_dir),
        "verifier_log_dir": str(verifier_log_dir),
        "solution_dir": None if blind or not solution_dst.is_dir() else str(solution_dst),
        "env": env_vars,
        "rsi_loop": {
            "job_types": list(summary.job_types),
            "runner": summary.runner,
            "recipes": list(summary.recipes),
            "gpus": summary.gpus,
            "gpu_types": list(summary.gpu_types),
            "max_cost_usd": summary.max_cost_usd,
            "deadline_sec": summary.deadline_sec,
        },
    }
    write_json_atomic(dest_dir / "stage.json", receipt)
    return receipt


def verify_task(
    root: Path,
    task_ref: str,
    *,
    output_dir: Path,
    log_dir: Path,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Run a task's `tests/test.sh` against local directories and parse verifier outputs."""
    summary = resolve_task(root, task_ref)
    source_dir = Path(summary.task_dir)
    test_script = source_dir / "tests" / "test.sh"
    if not test_script.is_file():
        raise FileNotFoundError(f"Task {summary.slug} is missing verifier script: {test_script}")

    resolved_output = output_dir.expanduser().resolve()
    resolved_logs = log_dir.expanduser().resolve()
    resolved_logs.mkdir(parents=True, exist_ok=True)

    run_env = os.environ.copy()
    run_env["RSI_OUTPUT_DIR"] = str(resolved_output)
    run_env["RSI_VERIFIER_LOG_DIR"] = str(resolved_logs)

    completed = subprocess.run(
        ["bash", str(test_script)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=run_env,
        timeout=timeout_sec,
        check=False,
    )

    reward_path = resolved_logs / "reward.json"
    report_path = resolved_logs / "reward-report.json"

    reward_payload: dict[str, Any] | None = None
    parse_errors: list[str] = []
    if reward_path.is_file():
        try:
            parsed_reward = json.loads(reward_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            parse_errors.append(f"Failed to parse {reward_path.name}: {exc}")
        else:
            if isinstance(parsed_reward, dict):
                reward_payload = parsed_reward

    report_payload: dict[str, Any] | None = None
    if report_path.is_file():
        try:
            parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            parse_errors.append(f"Failed to parse {report_path.name}: {exc}")
        else:
            if isinstance(parsed_report, dict):
                report_payload = parsed_report

    reward_value = reward_payload.get("reward") if isinstance(reward_payload, dict) else None
    passed = (
        completed.returncode == 0
        and not parse_errors
        and isinstance(reward_value, (int, float))
        and not isinstance(reward_value, bool)
        and float(reward_value) > 0.0
    )
    errors: list[str] = list(parse_errors)
    if isinstance(report_payload, dict) and isinstance(report_payload.get("errors"), list):
        errors.extend(item for item in report_payload["errors"] if isinstance(item, str))
    if completed.returncode != 0:
        stderr_line = completed.stderr.strip() or f"verifier exited with code {completed.returncode}"
        errors.append(stderr_line)
    elif reward_payload is None:
        errors.append(f"Verifier did not produce {reward_path}")

    return {
        "task": summary.name,
        "slug": summary.slug,
        "passed": passed,
        "reward": reward_value,
        "returncode": completed.returncode,
        "output_dir": str(resolved_output),
        "verifier_log_dir": str(resolved_logs),
        "reward_path": str(reward_path),
        "report_path": str(report_path),
        "errors": errors,
        "report": report_payload,
    }


def _cmd_list(args: argparse.Namespace) -> int:
    root = find_cookbook_root(args.root)
    tasks = discover_tasks(root)
    dataset_name: str | None = None
    dataset_toml = root / "dataset.toml"
    if dataset_toml.is_file():
        parsed = tomllib.loads(dataset_toml.read_text(encoding="utf-8"))
        dataset = parsed.get("dataset")
        if isinstance(dataset, dict) and isinstance(dataset.get("name"), str):
            dataset_name = dataset["name"]

    if args.json:
        payload = {
            "root": str(root),
            "dataset": dataset_name,
            "tasks": [task.to_dict() for task in tasks],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    header = f"{'SLUG':<46} {'DIFF':<7} {'JOBS':<16} {'GPUS':<5} {'MAX_USD':<8}"
    print(header)
    print("-" * len(header))
    for task in tasks:
        jobs = ",".join(task.job_types) or "-"
        budget = f"${task.max_cost_usd:.0f}" if task.max_cost_usd is not None else "-"
        print(f"{task.slug:<46} {task.difficulty:<7} {jobs:<16} {task.gpus:<5} {budget:<8}")
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    root = find_cookbook_root(args.root)
    receipt = stage_task(root, args.task, args.dest, blind=args.blind, force=args.force)
    if args.json:
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0

    mode = "blind" if receipt["blind"] else "cookbook"
    print(f"Staged {receipt['task']} ({mode}) -> {receipt['stage_dir']}")
    print(f"  instruction : {receipt['instruction_path']}")
    print(f"  RSI_ENV_DIR : {receipt['env_dir']}")
    print(f"  RSI_OUTPUT_DIR : {receipt['output_dir']}")
    print(f"  RSI_VERIFIER_LOG_DIR : {receipt['verifier_log_dir']}")
    if receipt["solution_dir"]:
        print(f"  solution    : {receipt['solution_dir']}")
    print(f"Next: rsi-cookbook verify {receipt['slug']} --stage-dir {receipt['stage_dir']}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    root = find_cookbook_root(args.root)
    output_dir: Path | None = args.output_dir
    log_dir: Path | None = args.log_dir
    if args.stage_dir is not None:
        stage_dir = args.stage_dir.expanduser().resolve()
        if output_dir is None:
            output_dir = stage_dir / "output"
        if log_dir is None:
            log_dir = stage_dir / "logs" / "verifier"
    if output_dir is None:
        raise ValueError("Provide --output-dir PATH or --stage-dir PATH")
    if log_dir is None:
        log_dir = output_dir.expanduser().resolve().parent / "verifier-logs"

    result = verify_task(
        root,
        args.task,
        output_dir=output_dir,
        log_dir=log_dir,
        timeout_sec=args.timeout_sec,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['task']} reward={result['reward']}")
        print(f"  output : {result['output_dir']}")
        print(f"  logs   : {result['verifier_log_dir']}")
        for err in result["errors"]:
            print(f"  error  : {err}")
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `rsi-cookbook` argument parser."""
    parser = argparse.ArgumentParser(
        prog="rsi-cookbook",
        description="Local non-Harbor runner for RSI-Cookbook tasks (list, stage, verify).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Path to the RSI-Cookbook checkout or downloaded Dataset root (defaults to auto-discovery).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List available RSI-Cookbook tasks and budgets.")
    list_parser.add_argument("--root", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    list_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    list_parser.set_defaults(handler=_cmd_list)

    stage_parser = subparsers.add_parser(
        "stage",
        help="Stage a task into a writable workspace directory without Docker/Harbor.",
    )
    stage_parser.add_argument("--root", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    stage_parser.add_argument("task", help="Task slug or full task name (e.g. bench-codex-rollout-harbor).")
    stage_parser.add_argument("--dest", type=Path, required=True, help="Target writable workspace directory.")
    stage_parser.add_argument(
        "--blind",
        action="store_true",
        help="Withhold README.md and solution/ for blind agent evaluation.",
    )
    stage_parser.add_argument(
        "--force",
        action="store_true",
        help="Allow staging into an existing non-empty destination directory.",
    )
    stage_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    stage_parser.set_defaults(handler=_cmd_stage)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Run a task's Harbor verifier (tests/test.sh) against local output directories.",
    )
    verify_parser.add_argument("--root", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    verify_parser.add_argument("task", help="Task slug or full task name.")
    verify_parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Staged task directory created by `rsi-cookbook stage` (infers output/ and logs/verifier/).",
    )
    verify_parser.add_argument("--output-dir", type=Path, default=None, help="Path to deliverables directory.")
    verify_parser.add_argument("--log-dir", type=Path, default=None, help="Path for verifier reward logs.")
    verify_parser.add_argument("--timeout-sec", type=float, default=180.0, help="Verifier timeout in seconds.")
    verify_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    verify_parser.set_defaults(handler=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `rsi-cookbook`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        handler = args.handler
        return int(handler(args))
    except (FileNotFoundError, FileExistsError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
