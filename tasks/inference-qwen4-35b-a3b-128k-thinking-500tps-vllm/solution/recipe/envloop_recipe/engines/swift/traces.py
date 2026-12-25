"""Read full tool trajectories with a deduplicated local PNG inventory."""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path
from typing import Any

from ..utils.fs import safe_path
from ..utils.json import parse_json


def read_traces(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records: list[dict[str, Any]] = []
    images: dict[str, str] = {}
    with safe_path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = parse_json(line)
            if isinstance(row, dict) and set(row) == {"png_sha256", "png_base64"}:
                digest, encoded = row["png_sha256"], row["png_base64"]
                if not isinstance(digest, str) or not isinstance(encoded, str) or digest in images:
                    raise ValueError(f"Invalid Swift PNG inventory at line {number}")
                raw = base64.b64decode(encoded, validate=True)
                if not raw.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError(f"Swift PNG content does not match the hash at line {number}")
                images[digest] = encoded
            else:
                records.append(validate_trace(row, number))
    if not records or any(ref not in images for row in records for ref in row["images"]):
        raise ValueError("Swift traces require records and every referenced PNG")
    if set(images) != {ref for row in records for ref in row["images"]}:
        raise ValueError("Swift traces contain unreferenced PNGs")
    return records, images


def validate_trace(row: Any, number: int) -> dict[str, Any]:
    required = {"messages", "tools", "images"}
    if not isinstance(row, dict) or not required <= row.keys() or row.keys() - required - {"loss_tokens"}:
        raise ValueError(f"Swift trace line {number} requires messages, tools and images")
    if "loss_tokens" in row and (type(row["loss_tokens"]) is not int or row["loss_tokens"] <= 0):
        raise ValueError(f"Invalid Swift trace loss token count at line {number}")
    messages, tools, images = row["messages"], row["tools"], row["images"]
    if not isinstance(images, list) or any(
        not isinstance(ref, str) or re.fullmatch("[0-9a-f]{64}", ref) is None for ref in images
    ):
        raise ValueError(f"Invalid Swift trace image references at line {number}")
    if not isinstance(tools, list) or not tools or any(
        not isinstance(tool, dict) or tool.get("type") != "function"
        or not isinstance(tool.get("function"), dict) or not isinstance(tool["function"].get("name"), str)
        for tool in tools
    ):
        raise ValueError(f"Invalid Swift trace tool definitions at line {number}")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Missing Swift trace messages at line {number}")
    placeholders = 0
    for message in messages:
        if not isinstance(message, dict) or set(message) - {"role", "content", "tool_calls", "tool_call_id"}:
            raise ValueError(f"Invalid Swift trace message at line {number}")
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant", "tool") or not isinstance(content, str):
            raise ValueError(f"Invalid Swift trace message role or content at line {number}")
        for marker in ("<video>", "<audio>", "<start-image>"):
            if marker in content:
                raise ValueError(f"Unsupported Swift trace media marker at line {number}")
        count = content.count("<image>")
        if count and role not in ("tool", "user"):
            raise ValueError(f"Swift trace images require a tool or user message at line {number}")
        placeholders += count
        if "tool_calls" in message and (
            role != "assistant" or not isinstance(message["tool_calls"], list) or not message["tool_calls"]
            or any(not isinstance(call, dict) or not isinstance(call.get("function"), dict)
                   or not isinstance(call["function"].get("name"), str)
                   or not isinstance(call["function"].get("arguments"), str) for call in message["tool_calls"])
        ):
            raise ValueError(f"Invalid Swift trace tool calls at line {number}")
    if placeholders != len(images) or not any(message["role"] == "user" for message in messages):
        raise ValueError(f"Swift trace prompt or image count is invalid at line {number}")
    if messages[-1]["role"] != "assistant" or not (messages[-1]["content"].strip() or messages[-1].get("tool_calls")):
        raise ValueError(f"Swift trace requires a nonempty assistant completion at line {number}")
    return row
