"""Convert downloaded ProxyHub trajectory evidence into per-call Record Dataset sources."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def convert_proxyhub_trajectory(raw: bytes, *, job_id: str, trial_id: str) -> list[dict[str, Any]]:
    """Convert raw ProxyHub `trajectory.jsonl` bytes into one record dict per model call."""
    from envhub.trajectory.evidence import parse

    complete, events = parse(raw)
    if not complete:
        raise ValueError("TRAJECTORY_INCOMPLETE: capture is incomplete; keep the original evidence for diagnosis.")
    calls: dict[str, dict[int, dict[str, Any]]] = {}
    observed: dict[tuple[str, int], set[str]] = {}
    for event in events:
        call_id = str(event["request_id"])
        attempt = int(event["attempt"])
        kind = str(event["event"])
        seen = observed.setdefault((call_id, attempt), set())
        if "result" in seen or (kind in seen and kind != "chunk") or (kind != "request" and "request" not in seen):
            raise ValueError("TRAJECTORY_INVALID: event order is invalid.")
        seen.add(kind)
        item = calls.setdefault(call_id, {}).setdefault(
            attempt,
            {
                "attempt": attempt,
                "request": None,
                "events": [],
                "response": None,
                "complete": False,
                "usage": None,
            },
        )
        if kind == "request":
            body = event.get("body")
            if not isinstance(body, dict):
                raise ValueError("TRAJECTORY_INVALID: missing request body.")
            item["request"] = body
        elif kind == "chunk":
            chunk_body = event.get("body")
            if not isinstance(chunk_body, (str, dict)):
                raise ValueError("TRAJECTORY_INVALID: invalid stream chunk.")
            events_list = item["events"]
            if isinstance(events_list, list):
                events_list.append(chunk_body)
        elif kind == "response":
            item["response"] = event.get("body")
        else:
            call_complete = event.get("complete")
            usage = event.get("usage")
            if type(call_complete) is not bool or not isinstance(usage, (dict, type(None))):
                raise ValueError("TRAJECTORY_INVALID: invalid result.")
            item["complete"] = call_complete
            item["usage"] = usage
    if not calls:
        raise ValueError("TRAJECTORY_EMPTY")
    records: list[dict[str, Any]] = []
    for call_id, attempts in calls.items():
        if any(not {"request", "result"} <= observed[(call_id, attempt)] for attempt in attempts):
            raise ValueError("TRAJECTORY_INVALID: an attempt has no request or terminal result.")
        ordered = [attempts[attempt] for attempt in sorted(attempts)]
        records.append(
            {
                "job_id": job_id,
                "trial_id": trial_id,
                "call_id": call_id,
                "attempts": ordered,
                "complete": bool(ordered[-1]["complete"]),
                "capture_complete": bool(complete),
            }
        )
    return records


def write_record_dataset_source(
    *,
    raw: bytes,
    job_id: str,
    trial_id: str,
    name: str,
    version: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Write `train/records.jsonl` and `dataset.toml` for converted ProxyHub call records."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*", name):
        raise ValueError("--name must be namespace/name.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", version) or version == "latest":
        raise ValueError("--version must be an explicit version.")
    rows = convert_proxyhub_trajectory(raw, job_id=job_id, trial_id=trial_id)
    content = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output_dir / "train").mkdir()
    (output_dir / "train/records.jsonl").write_bytes(content)
    (output_dir / "dataset.toml").write_text(
        'schema = "envloop.dataset/v1"\n\n[dataset]\n'
        f"name = {json.dumps(name)}\nversion = {json.dumps(version)}\ntype = \"record\"\n\n"
        '[splits.train]\npath = "train/records.jsonl"\n\n[publication]\nprivate = true\n',
        encoding="utf-8",
    )
    succeeded = sum(bool(row["complete"]) for row in rows)
    return {
        "records": len(rows),
        "successful_calls": succeeded,
        "failed_calls": len(rows) - succeeded,
        "capture_complete": True,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "records_sha256": hashlib.sha256(content).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = write_record_dataset_source(
            raw=args.input.read_bytes(),
            job_id=args.job_id,
            trial_id=args.trial_id,
            name=args.name,
            version=args.version,
            output_dir=args.output,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
