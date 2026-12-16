"""Verifier for envloop/bench-codex-rollout-harbor deliverables in /output."""

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

_RUNNER_RE = re.compile(r"^envloop/harbor@[0-9a-f]{40}$")
_SECRET_RE = re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}")


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate(output_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    profile_path = output_dir / "profile.json"
    request_path = output_dir / "request.json"
    report_path = output_dir / "report.json"

    for required in (profile_path, request_path, report_path):
        if not required.is_file():
            errors.append(f"Missing required deliverable: {required.name}")
    if errors:
        return 0, errors

    try:
        raw_texts = {p.name: p.read_text(encoding="utf-8") for p in (profile_path, request_path, report_path)}
        for fname, text in raw_texts.items():
            if _SECRET_RE.search(text):
                errors.append(f"Potential plaintext credential leaked in {fname}")
        profile = json.loads(raw_texts["profile.json"])
        request = json.loads(raw_texts["request.json"])
        report = json.loads(raw_texts["report.json"])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, [f"Failed to parse JSON deliverables: {exc}"]

    if not isinstance(profile, dict) or profile.get("schema") != "envloop.profile/v5" or profile.get("type") != "bench":
        errors.append("profile.json must declare schema='envloop.profile/v5' and type='bench'")
    runner = profile.get("runner") if isinstance(profile, dict) else None
    if not isinstance(runner, str) or not _RUNNER_RE.fullmatch(runner):
        errors.append("profile.json must pin runner='envloop/harbor@<40-hex-commit>'")
    params = profile.get("params") if isinstance(profile, dict) else None
    if not isinstance(params, dict):
        errors.append("profile.json is missing params object")
    else:
        if params.get("agent_name") != "codex" or params.get("model_protocol") != "openai-responses":
            errors.append("profile.json params must configure codex with openai-responses")
        if params.get("proxyhub") is not True or params.get("publish_dataset") is not True:
            errors.append("profile.json params must enable proxyhub=true and publish_dataset=true")
    if not isinstance(profile, dict) or profile.get("secret_params") != ["model_api_key"]:
        errors.append("profile.json must declare secret_params=['model_api_key']")

    spec = request.get("spec") if isinstance(request, dict) else None
    if not isinstance(request, dict) or not isinstance(request.get("request_id"), str) or not request["request_id"]:
        errors.append("request.json must contain a non-empty request_id")
    if not isinstance(spec, dict) or spec.get("schema") != "envloop.job/v2" or spec.get("type") != "bench":
        errors.append("request.json spec must declare schema='envloop.job/v2' and type='bench'")
    else:
        dataset = (spec.get("inputs") or {}).get("dataset") if isinstance(spec.get("inputs"), dict) else None
        uri = dataset.get("uri") if isinstance(dataset, dict) else None
        if not isinstance(uri, str) or not uri.startswith("envloop://datasets/") or uri.endswith("@latest"):
            errors.append("request.json must pin an explicit envloop://datasets/... version")
        budget = spec.get("budget")
        max_cost = budget.get("max_cost_usd") if isinstance(budget, dict) else None
        if isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or not math.isfinite(max_cost) or max_cost <= 0:
            errors.append("request.json budget.max_cost_usd must be finite and positive")

    if not isinstance(report, dict) or report.get("status") != "succeeded":
        errors.append("report.json must record status='succeeded'")

    return (1 if not errors else 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--verifier-log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    reward, errors = evaluate(args.output_dir)
    report: dict[str, Any] = {
        "task": "envloop/bench-codex-rollout-harbor",
        "status": "completed",
        "reward": reward,
        "errors": errors,
    }
    _write_atomic(args.verifier_log_dir / "reward-report.json", report)
    _write_atomic(args.verifier_log_dir / "reward.json", {"reward": reward})


if __name__ == "__main__":
    main()
