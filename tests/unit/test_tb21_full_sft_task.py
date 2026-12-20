"""Unit tests for train-qwen38-27b-tb21-full-sft-swift-vllm verifier and planner guards."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = REPO_ROOT / "tasks/train-qwen38-27b-tb21-full-sft-swift-vllm"


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tb21_full_sft_verifier_rejects_contamination_and_lora_drift(tmp_path: Path) -> None:
    run_mod = _load(TASK_DIR / "solution/run.py", "tb21_run")
    verify_mod = _load(TASK_DIR / "tests/verify.py", "tb21_verify")

    env_dir = TASK_DIR / "environment"
    out = tmp_path / "output"
    out.mkdir()
    plan = run_mod.build_plan(env_dir=env_dir)
    data_recipe = run_mod.load_data_recipe(env_dir=env_dir)
    train_profile = run_mod.build_train_profile(env_dir=env_dir)
    report: dict[str, Any] = {
        "task": run_mod.TASK_NAME,
        "mode": "prepared",
        "status": "prepared",
        "plan": plan,
        "train_profile": train_profile["profile"],
        "cleanup_errors": [],
    }
    (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (out / "data-recipe.json").write_text(json.dumps(data_recipe), encoding="utf-8")
    (out / "train-profile.json").write_text(json.dumps(train_profile), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")

    reward, errors = verify_mod.evaluate(out)
    assert reward == 1 and errors == []

    # Blacklisted Terminal-Bench source must fail verification
    bad_recipe = dict(data_recipe, sources=[{"name": "leak", "hf_dataset": "yoonholee/terminalbench-trajectories", "weight": 1.0}])
    (out / "data-recipe.json").write_text(json.dumps(bad_recipe), encoding="utf-8")
    reward, errors = verify_mod.evaluate(out)
    assert reward == 0 and any("blacklisted" in e for e in errors)
    (out / "data-recipe.json").write_text(json.dumps(data_recipe), encoding="utf-8")

    # Non-zero lora_rank or non-all_assistant must fail verification
    bad_profile = json.loads(json.dumps(train_profile))
    bad_profile["train"]["params"]["lora_rank"] = 16
    (out / "train-profile.json").write_text(json.dumps(bad_profile), encoding="utf-8")
    reward, errors = verify_mod.evaluate(out)
    assert reward == 0 and any("full-parameter" in e for e in errors)
