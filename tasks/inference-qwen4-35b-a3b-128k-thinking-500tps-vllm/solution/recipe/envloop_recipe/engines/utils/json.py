"""Strict JSON: duplicate keys and nonfinite numbers are rejected."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .fs import safe_path


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _constant(value: str) -> Any:
    raise ValueError(f"Nonfinite JSON: {value}")


def parse_json(text: str) -> Any:
    value: Any = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)

    def check(item: Any) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Nonfinite JSON number")
        if isinstance(item, dict):
            for child in item.values():
                check(child)
        if isinstance(item, list):
            for child in item:
                check(child)

    check(value)
    return value


def read_json(path: str | Path) -> Any:
    return parse_json(safe_path(path).read_text(encoding="utf-8"))
