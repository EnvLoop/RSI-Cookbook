"""Validated text-only conversation records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.fs import safe_path, safe_tree
from ..utils.json import parse_json


def input_file(
    directory: str | Path,
    names: tuple[str, ...] = ("data.jsonl", "records.jsonl", "train.jsonl"),
) -> Path:
    root = safe_tree(directory)
    if any(
        Path(name).is_absolute() or len(Path(name).parts) != 1 or name in (".", "..")
        for name in names
    ):
        raise ValueError("Input filenames must be contained leaf names")
    candidates = [root / name for name in names if (root / name).is_file()]
    if not candidates:
        candidates = sorted(root.rglob("*.jsonl"))
    if len(candidates) != 1:
        raise ValueError("Data slot must contain one unambiguous JSONL input")
    return safe_path(candidates[0])


def read_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for number, line in enumerate(
        safe_path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = parse_json(line)
        if isinstance(row, dict) and set(row) & {
            "image",
            "images",
            "video",
            "videos",
            "audio",
            "audios",
        }:
            raise ValueError(f"Row {number}: multimodal records are unsupported")
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(
                f"Row {number}: nonempty prompt and final assistant required"
            )
        for message in messages:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)
                or not message["content"].strip()
            ):
                raise ValueError(
                    f"Row {number}: only nonempty text messages are supported"
                )
        if messages[-1]["role"] != "assistant" or not any(
            m["role"] == "user" for m in messages[:-1]
        ):
            raise ValueError(f"Row {number}: prompt and final assistant required")
        records.append(row)
    if not records:
        raise ValueError("Training data must contain records")
    return records
