"""Unit tests for local non-Harbor runner CLI, test.sh paths, and ENVLOOP_* credential fallback."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from rsi_cookbook.cli import resolve_envloop_env
from rsi_cookbook.runner import discover_tasks, stage_task, verify_task
from rsi_cookbook.runner import main as runner_main

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_TASK_SLUGS = [
    "bench-codex-rollout-harbor",
    "inference-qwen38-27b-128k-thinking-500tps-vllm",
    "inference-qwen38-27b-no-thinking-500tps-vllm",
    "inference-qwen4-35b-a3b-128k-thinking-500tps-vllm",
    "sandbox-sft-data-process",
    "train-qwen35-0-8b-lora-sft-swift",
    "train-qwen38-27b-caxworld-lora-sft-swift-vllm",
    "train-qwen38-27b-tb21-full-sft-swift-vllm",
    "train-qwen4-35b-a3b-lora-sft-swift-vllm",
]
ORACLE_TASK_SLUGS = [
    slug for slug in ALL_TASK_SLUGS if slug != "inference-qwen4-35b-a3b-128k-thinking-500tps-vllm"
]


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = list(sys.path)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    return module


def test_resolve_envloop_env_prefers_scoped_and_falls_back_atomically(tmp_path: Path) -> None:
    generic = {
        "ENVLOOP_BASE_URL": "https://staging.example.test/api",
        "ENVLOOP_API_KEY": "generic-key",
        "ENVLOOP_WORKSPACE_ID": "ws-generic",
        "ENVLOOP_PROJECT_ID": "proj-generic",
    }
    scoped_prod = {
        "ENVLOOP_PROD_BASE_URL": "https://api.envloop.ai",
        "ENVLOOP_PROD_API_KEY": "prod-key",
        "ENVLOOP_PROD_WORKSPACE_ID": "ws-prod",
        "ENVLOOP_PROD_PROJECT_ID": "proj-prod",
    }

    # Complete scoped set wins over generic variables.
    resolved_scoped = resolve_envloop_env(
        "prod",
        base_env={**generic, **scoped_prod},
        cli_home=tmp_path,
        require_prod_origin=True,
    )
    assert resolved_scoped["ENVLOOP_BASE_URL"] == "https://api.envloop.ai"
    assert resolved_scoped["ENVLOOP_API_KEY"] == "prod-key"
    assert resolved_scoped["ENVLOOP_WORKSPACE_ID"] == "ws-prod"
    assert resolved_scoped["ENVLOOP_PROJECT_ID"] == "proj-prod"
    assert resolved_scoped["ENVLOOP_HOME"] == str(tmp_path)

    # Absent scoped set falls back cleanly to generic ENVLOOP_* (rsi-agent layout).
    resolved_fallback = resolve_envloop_env("staging", base_env=generic, cli_home=tmp_path)
    assert resolved_fallback["ENVLOOP_BASE_URL"] == "https://staging.example.test/api"
    assert resolved_fallback["ENVLOOP_API_KEY"] == "generic-key"

    # Active mode reads generic ENVLOOP_* directly without enforcing prod origin.
    resolved_active = resolve_envloop_env("active", base_env=generic, require_prod_origin=True)
    assert resolved_active["ENVLOOP_BASE_URL"] == "https://staging.example.test/api"

    # Partial scoped set is refused so credentials are never mixed across environments.
    partial = {**generic, "ENVLOOP_PROD_BASE_URL": "https://api.envloop.ai"}
    with pytest.raises(ValueError, match="ENVLOOP_PROD_API_KEY"):
        resolve_envloop_env("prod", base_env=partial)

    # Prod origin check still rejects non-prod URL when env_name == "prod".
    with pytest.raises(ValueError, match="production API origin"):
        resolve_envloop_env("prod", base_env=generic, require_prod_origin=True)


def test_task_live_scripts_support_envloop_fallback_and_active(tmp_path: Path) -> None:
    generic = {
        "ENVLOOP_BASE_URL": "https://staging.example.test/api",
        "ENVLOOP_API_KEY": "generic-key",
        "ENVLOOP_WORKSPACE_ID": "ws-1",
        "ENVLOOP_PROJECT_ID": "proj-1",
    }
    swift_run = _load_module(
        REPO_ROOT / "tasks/train-qwen35-0-8b-lora-sft-swift/solution/run.py",
        "test_swift_run",
    )
    caxworld_run = _load_module(
        REPO_ROOT / "tasks/train-qwen38-27b-caxworld-lora-sft-swift-vllm/solution/run.py",
        "test_caxworld_run",
    )

    resolved_swift = swift_run.resolve_envloop_env("local", tmp_path, base_env=generic)
    assert resolved_swift["ENVLOOP_API_KEY"] == "generic-key"
    assert resolved_swift["ENVLOOP_HOME"] == str(tmp_path)

    resolved_cax_active = caxworld_run.resolve_envloop_env("active", tmp_path, base_env=generic)
    assert resolved_cax_active["ENVLOOP_BASE_URL"] == "https://staging.example.test/api"

    with pytest.raises(ValueError, match="production API origin"):
        caxworld_run.resolve_envloop_env("prod", tmp_path, base_env=generic)

    with pytest.raises(ValueError, match="ENVLOOP_LOCAL_API_KEY"):
        swift_run.resolve_envloop_env(
            "local",
            tmp_path,
            base_env={**generic, "ENVLOOP_LOCAL_BASE_URL": "http://127.0.0.1:5173/api"},
        )


def test_runner_list_discovers_all_tasks(capsys: pytest.CaptureFixture[str]) -> None:
    tasks = discover_tasks(REPO_ROOT)
    assert [t.slug for t in tasks] == ALL_TASK_SLUGS

    rc = runner_main(["list", "--root", str(REPO_ROOT), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"] == "envloop/rsi-cookbook"
    assert [item["slug"] for item in payload["tasks"]] == ALL_TASK_SLUGS


def test_runner_stage_modes_and_guards(tmp_path: Path) -> None:
    cookbook_dir = tmp_path / "cookbook"
    receipt = stage_task(REPO_ROOT, "envloop/bench-codex-rollout-harbor", cookbook_dir, blind=False)
    assert receipt["slug"] == "bench-codex-rollout-harbor"
    assert (cookbook_dir / "instruction.md").is_file()
    assert (cookbook_dir / "environment/settings.example.toml").is_file()
    assert (cookbook_dir / "solution/solve.sh").is_file()
    assert not (cookbook_dir / "README.md").exists()
    assert not (cookbook_dir / "tests").exists()
    assert (cookbook_dir / "stage.json").is_file()
    # Tasks must not ship per-task README.md files that could leak solutions.
    assert not list((REPO_ROOT / "tasks").glob("*/README.md"))

    # Re-staging without --force fails on non-empty directory.
    with pytest.raises(FileExistsError):
        stage_task(REPO_ROOT, "bench-codex-rollout-harbor", cookbook_dir)

    # Blind mode with --force removes README.md and solution/.
    blind_receipt = stage_task(REPO_ROOT, "bench-codex-rollout-harbor", cookbook_dir, blind=True, force=True)
    assert blind_receipt["blind"] is True
    assert blind_receipt["solution_dir"] is None
    assert not (cookbook_dir / "solution").exists()
    assert not (cookbook_dir / "README.md").exists()
    assert (cookbook_dir / "environment/settings.example.toml").is_file()

    # Destination overlapping source task directory is rejected.
    with pytest.raises(ValueError, match="overlap"):
        stage_task(REPO_ROOT, "bench-codex-rollout-harbor", REPO_ROOT / "tasks/bench-codex-rollout-harbor", force=True)


def test_runner_verify_fails_on_empty_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    stage_dir = tmp_path / "empty-stage"
    stage_task(REPO_ROOT, "bench-codex-rollout-harbor", stage_dir, blind=True)

    rc = runner_main(["verify", "bench-codex-rollout-harbor", "--root", str(REPO_ROOT), "--stage-dir", str(stage_dir), "--json"])
    assert rc == 1
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is False
    assert result["reward"] == 0
    assert result["errors"]


@pytest.mark.parametrize("slug", ORACLE_TASK_SLUGS)
def test_stage_solve_verify_oracle_loop_without_harbor(slug: str, tmp_path: Path) -> None:
    stage_dir = tmp_path / slug
    receipt = stage_task(REPO_ROOT, slug, stage_dir, blind=False)
    solve_sh = Path(receipt["solution_dir"]) / "solve.sh"
    assert solve_sh.is_file()

    env = os.environ.copy()
    env.update(receipt["env"])
    completed = subprocess.run(
        ["bash", str(solve_sh)],
        cwd=str(stage_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"solve.sh failed for {slug}: {completed.stderr}"

    result = verify_task(
        REPO_ROOT,
        slug,
        output_dir=Path(receipt["output_dir"]),
        log_dir=Path(receipt["verifier_log_dir"]),
    )
    if slug == "train-qwen4-35b-a3b-lora-sft-swift-vllm":
        assert result["passed"] is False
        assert result["reward"] == 0
        report = json.loads(Path(result["report_path"]).read_text())
        assert report["status"] == "prepared"
        assert "Prepared files" in report["errors"][0]
    else:
        assert result["passed"] is True, f"verify failed for {slug}: {result}"
        assert result["reward"] == 1
    assert Path(result["reward_path"]).is_file()
    assert Path(result["report_path"]).is_file()


def test_qwen4_synthetic_preparation_without_git(tmp_path: Path) -> None:
    task_dir = REPO_ROOT / "tasks" / "train-qwen4-35b-a3b-lora-sft-swift-vllm"
    output_dir = tmp_path / "prepared"
    completed = subprocess.run(
        [sys.executable, str(task_dir / "solution" / "prepare.py"), "--output", str(output_dir)],
        env={**os.environ, "PATH": str(tmp_path / "no-executables")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    declaration = json.loads((output_dir / "dataset.json").read_text())
    assert "source" not in declaration
    assert declaration["publication"]["private"] is True
    records = (output_dir / "dataset" / "records.jsonl").read_text().splitlines()
    assert len(records) == 8
    assert all(json.loads(record)["images"] for record in records)


def test_qwen4_128k_task_stage_and_verify_positive_and_negative(tmp_path: Path) -> None:
    slug = "inference-qwen4-35b-a3b-128k-thinking-500tps-vllm"
    task_dir = REPO_ROOT / "tasks" / slug
    assert not (task_dir / "README.md").exists()

    stage_dir = tmp_path / "stage"
    receipt = stage_task(REPO_ROOT, slug, stage_dir, blind=True)
    assert receipt["solution_dir"] is None
    assert (stage_dir / "instruction.md").is_file()
    for name in ("inference.job.json", "bench.job.json", "protocol.json"):
        assert (stage_dir / "environment" / name).is_file()

    # Empty output fails verification.
    empty_res = verify_task(
        REPO_ROOT,
        slug,
        output_dir=Path(receipt["output_dir"]),
        log_dir=Path(receipt["verifier_log_dir"]),
    )
    assert empty_res["passed"] is False
    assert empty_res["reward"] == 0

    def _write_valid(out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("inference.job.json", "bench.job.json", "protocol.json"):
            (out_dir / name).write_text((stage_dir / "environment" / name).read_text(encoding="utf-8"), encoding="utf-8")
        (out_dir / "recipe-config.json").write_text(
            json.dumps(
                {
                    "model": "Qwen/Qwen4-35B-A3B",
                    "revision": "849378c8db0d4537b7c6731738147378729d8920",
                    "tensor_parallel_size": 2,
                    "data_parallel_size": 1,
                    "max_model_len": 131072,
                    "engine_args": {
                        "enable_prefix_caching": False,
                        "reasoning_parser": "qwen4",
                        "tokenizer_mode": "qwen4",
                        "trust_remote_code": True,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        nonce = "0123456789abcdef0123456789abcdef"
        (out_dir / "probe-chat.json").write_text(
            json.dumps(
                {
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": True},
                    "messages": [{"role": "user", "content": f"{nonce} REQUEST-NONCE {nonce}\nCompute 2 + 2."}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        c16_min = 2800.0
        tps_per_gpu = c16_min / 2.0
        tps_per_dollar = round(tps_per_gpu / 7.79, 4)
        (out_dir / "report.json").write_text(
            json.dumps(
                {
                    "status": "succeeded",
                    "stage": "full",
                    "model": "Qwen/Qwen4-35B-A3B",
                    "revision": "849378c8db0d4537b7c6731738147378729d8920",
                    "hardware": {"gpus": 2, "gpu_type": "H100", "replicas": 1},
                    "aggregate_output_tps_c16_min": c16_min,
                    "c16_stability_ratio": 0.94,
                    "ttft_p95_sec": 4.0,
                    "c1_output_tps": 1100.0,
                    "quality_dev": {"passed": 19, "total": 20, "pass_rate": 0.95},
                    "cached_tokens": 0,
                    "cold_start_ready_sec": 780,
                    "tps_per_gpu": tps_per_gpu,
                    "throughput_per_gpu_dollar": tps_per_dollar,
                    "gate_checks": {
                        "aggregate_output_tps_c16_min": {"pass": True, "value": c16_min},
                        "c16_stability_ratio": {"pass": True, "value": 0.94},
                        "ttft_p95_sec": {"pass": True, "value": 4.0},
                        "c1_output_tps": {"pass": True, "value": 1100.0},
                        "quality_dev_pass_rate": {"pass": True, "value": 0.95},
                        "cached_tokens": {"pass": True, "value": 0},
                        "cold_start_ready_sec": {"pass": True, "value": 780},
                        "throughput_per_gpu_dollar": {"pass": True, "value": tps_per_dollar},
                    },
                    "gates_passed": True,
                    "gate_failures": [],
                    "budget_compliance": {
                        "iteration_total_cost_usd": 3.5,
                        "within_total_budget_usd": True,
                        "within_max_iter_cost_usd": True,
                    },
                    "jobs": {
                        "inference_job_id": "job_01SYNTHETICINFER0000000001",
                        "bench_job_id": "job_01SYNTHETICBENCH0000000001",
                    },
                    "cleanup": {
                        "cleanup_confirmed": True,
                        "active_gpu_jobs_remaining": 0,
                        "inference_job_final_status": "cancelled",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    valid_out = tmp_path / "valid-out"
    _write_valid(valid_out)
    ok = verify_task(REPO_ROOT, slug, output_dir=valid_out, log_dir=tmp_path / "valid-logs")
    assert ok["passed"] is True, f"Expected pass, got: {ok}"
    assert ok["reward"] == 1

    # Negative invariant mutations must all fail.
    mutations: list[tuple[str, str, Any]] = [
        ("gpus_over_2", "inference.job.json", lambda d: d["spec"]["resources"].update({"gpus": 4})),
        ("h200_rejected", "inference.job.json", lambda d: d["spec"]["resources"].update({"gpu_type": "H200"})),
        ("low_ram", "inference.job.json", lambda d: d["spec"]["resources"].update({"memory_mb": 65536})),
        ("budget_over_10", "inference.job.json", lambda d: d["spec"]["budget"].update({"max_cost_usd": 12.0})),
        ("prefix_cache_on", "recipe-config.json", lambda d: d["engine_args"].update({"enable_prefix_caching": True})),
        ("wrong_parser", "recipe-config.json", lambda d: d["engine_args"].update({"reasoning_parser": "qwen3"})),
        ("protocol_efficiency_below_roofline90", "protocol.json", lambda d: d["hard_gates"].update({"throughput_per_gpu_dollar_min": 178.0})),
        ("efficiency_below_roofline90", "report.json", lambda d: d.update({"throughput_per_gpu_dollar": 170.0})),
        ("below_roofline90_tps", "report.json", lambda d: d.update({"aggregate_output_tps_c16_min": 2700.0})),
        ("stability_over_1", "report.json", lambda d: d.update({"c16_stability_ratio": 1.05})),
        ("cached_nonzero", "report.json", lambda d: d.update({"cached_tokens": 64})),
        ("ttft_slow", "report.json", lambda d: d.update({"ttft_p95_sec": 5.0})),
        ("cold_start_slow", "report.json", lambda d: d.update({"cold_start_ready_sec": 1201})),
        ("cleanup_unconfirmed", "report.json", lambda d: d["cleanup"].update({"cleanup_confirmed": False})),
    ]
    for label, filename, mutator in mutations:
        bad_out = tmp_path / f"bad-{label}"
        _write_valid(bad_out)
        payload = json.loads((bad_out / filename).read_text(encoding="utf-8"))
        mutator(payload)
        (bad_out / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        res = verify_task(REPO_ROOT, slug, output_dir=bad_out, log_dir=tmp_path / f"logs-{label}")
        assert res["passed"] is False, f"Mutation {label} unexpectedly passed"
        assert res["reward"] == 0


def test_qwen38_128k_verifier_rejects_h200(tmp_path: Path) -> None:
    slug = "inference-qwen38-27b-128k-thinking-500tps-vllm"
    stage_dir = tmp_path / slug
    receipt = stage_task(REPO_ROOT, slug, stage_dir, blind=False)
    env = os.environ.copy()
    env.update(receipt["env"])
    completed = subprocess.run(
        ["bash", str(Path(receipt["solution_dir"]) / "solve.sh")],
        cwd=str(stage_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    infer_path = Path(receipt["output_dir"]) / "inference.job.json"
    infer_payload = json.loads(infer_path.read_text(encoding="utf-8"))
    infer_payload["spec"]["resources"]["gpu_type"] = "H200"
    infer_path.write_text(json.dumps(infer_payload, indent=2), encoding="utf-8")

    res = verify_task(
        REPO_ROOT,
        slug,
        output_dir=Path(receipt["output_dir"]),
        log_dir=Path(receipt["verifier_log_dir"]),
    )
    assert res["passed"] is False
    assert res["reward"] == 0
    assert any("H100" in err for err in res["errors"])


def test_qwen38_128k_verifier_enforces_split_gates_and_rejects_bypasses(tmp_path: Path) -> None:
    slug = "inference-qwen38-27b-128k-thinking-500tps-vllm"
    stage_dir = tmp_path / "base-stage"
    receipt = stage_task(REPO_ROOT, slug, stage_dir, blind=False)
    env = os.environ.copy()
    env.update(receipt["env"])
    completed = subprocess.run(
        ["bash", str(Path(receipt["solution_dir"]) / "solve.sh")],
        cwd=str(stage_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    base_out = Path(receipt["output_dir"])
    base_files = {p.name: p.read_text(encoding="utf-8") for p in base_out.iterdir() if p.is_file()}

    # Oracle already has perf.all_content_nonempty=False (allowed for 4K long thinking).
    ok = verify_task(REPO_ROOT, slug, output_dir=base_out, log_dir=tmp_path / "ok-logs")
    assert ok["passed"] is True, ok

    mutations: list[tuple[str, str, Any]] = [
        ("gpus_over_2", "inference.job.json", lambda d: d["spec"]["resources"].update({"gpus": 4})),
        ("max_replicas_gt_1", "inference.job.json", lambda d: d["spec"]["scaling"].update({"max_replicas": 2})),
        ("budget_over_15", "inference.job.json", lambda d: d["spec"]["budget"].update({"max_cost_usd": 16})),
        ("bool_gpus", "inference.job.json", lambda d: d["spec"]["resources"].update({"gpus": True})),
        ("protocol_gpus_over_2", "protocol.json", lambda d: d["hardware_envelope"].update({"max_gpus": 4})),
        ("protocol_total_budget_over_75", "protocol.json", lambda d: d["budget_policy"].update({"total_budget_usd": 76.0})),
        ("protocol_efficiency_below_32", "protocol.json", lambda d: d["hard_gates"].update({"throughput_per_gpu_dollar_min": 31.9})),
        ("perf_no_ignore_eos", "protocol.json", lambda d: d["perf_policy"].update({"ignore_eos": False})),
        ("quality_ignore_eos", "protocol.json", lambda d: d["quality_policy"].update({"ignore_eos": True})),
        ("efficiency_below_32", "report.json", lambda d: d.update({"throughput_per_gpu_dollar": 31.9})),
        ("decode_below_500", "report.json", lambda d: d.update({"c16_decode_output_tps_min": 499.9})),
        ("input_below_16k", "report.json", lambda d: d.update({"c16_aggregate_input_tps_min": 15999.0})),
        ("stability_over_1", "report.json", lambda d: d.update({"c16_stability_ratio": 1.05})),
        ("ttft_over_100", "report.json", lambda d: d.update({"ttft_p95_sec": 100.5})),
        ("cold_start_over_1200", "report.json", lambda d: d.update({"cold_start_ready_sec": 1201})),
        ("cached_nonzero", "report.json", lambda d: d.update({"cached_tokens": 1})),
        ("cached_bool_false", "report.json", lambda d: d.update({"cached_tokens": False})),
        ("http_failures_nonzero", "report.json", lambda d: d.update({"http_failures": 1})),
        ("perf_short_output", "report.json", lambda d: d["perf"].update({"completion_tokens_min": 4095})),
        ("perf_no_reasoning", "report.json", lambda d: d["perf"].update({"all_reasoning_observable": False})),
        ("quality_empty_content", "report.json", lambda d: d["quality_dev"].update({"all_content_nonempty": False})),
        ("quality_not_stop", "report.json", lambda d: d["quality_dev"].update({"all_finish_reason_stop": False})),
        ("nan_string_bypass", "report.json", lambda d: d.update({"c16_decode_output_tps_min": "NaN"})),
    ]
    for label, filename, mutator in mutations:
        bad_out = tmp_path / f"bad-{label}"
        bad_out.mkdir()
        for name, content in base_files.items():
            (bad_out / name).write_text(content, encoding="utf-8")
        payload = json.loads((bad_out / filename).read_text(encoding="utf-8"))
        mutator(payload)
        (bad_out / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        res = verify_task(REPO_ROOT, slug, output_dir=bad_out, log_dir=tmp_path / f"logs-{label}")
        assert res["passed"] is False, f"Mutation {label} unexpectedly passed"
        assert res["reward"] == 0


def test_rsi_cookbook_project_skill_layout_and_frontmatter() -> None:
    canonical = REPO_ROOT / ".agents/skills/rsi-cookbook/SKILL.md"
    claude_link = REPO_ROOT / ".claude/skills/rsi-cookbook/SKILL.md"
    scaffold = REPO_ROOT / ".agents/skills/rsi-cookbook/references/task-scaffold.md"

    assert canonical.is_file()
    assert claude_link.is_file()
    assert claude_link.resolve() == canonical.resolve()
    assert scaffold.is_file()

    text = canonical.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    frontmatter = text.split("---\n", 2)[1]
    assert "name: rsi-cookbook" in frontmatter
    assert "description:" in frontmatter
    assert "Iron Law: Open-Source Information Security" in text
    assert "AK" in text and "ENVLOOP_API_KEY" in text


def test_repository_opensource_security_hygiene() -> None:
    import re

    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        text=True,
    ).splitlines()
    secret_re = re.compile(
        r"(AKIA[0-9A-Z]{16}|LTAI[A-Za-z0-9]{12,}|AKID[A-Za-z0-9]{16,}|"
        r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----|r2\.cloudflarestorage\.com|"
        r"X-Amz-Signature=[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._-]{20,})"
    )
    internal_re = re.compile(
        r"\b(zhanglezhong|zlz|xuanji|envplatform_vast_search|vast_live_market|JobMaster|SkyPilot)\b|"
        r"/internal/serving/resolve",
        re.IGNORECASE,
    )
    skip = {
        "tests/unit/test_runner_and_env.py",
        ".agents/skills/rsi-cookbook/SKILL.md",
    }
    violations: list[str] = []
    for rel in tracked:
        if rel in skip:
            continue
        path = REPO_ROOT / rel
        if not path.is_file() or path.is_symlink():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), 1):
            if secret_re.search(line):
                violations.append(f"secret pattern in {rel}:{lineno}")
            if internal_re.search(line):
                violations.append(f"internal/personal exposure in {rel}:{lineno}: {line.strip()[:80]}")
    assert not violations, "Open-source security hygiene violations:\n" + "\n".join(violations)
