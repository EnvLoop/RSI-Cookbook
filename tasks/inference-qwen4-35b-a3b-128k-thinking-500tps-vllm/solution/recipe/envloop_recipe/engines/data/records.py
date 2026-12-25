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


def read_agent_records(path: str | Path) -> list[dict[str, Any]]:
    """Validated multi-turn text and tool-calling agent trajectory records."""
    annotations = {"id", "ability", "language"}
    allowed_row_keys = {"messages", "tools"} | annotations
    allowed_message_keys = {"role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content"}
    records: list[dict[str, Any]] = []
    for number, line in enumerate(
        safe_path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = parse_json(line)
        if not isinstance(row, dict):
            raise ValueError(f"Row {number}: expected a JSON object")
        if set(row) & {"image", "images", "video", "videos", "audio", "audios"}:
            raise ValueError(f"Row {number}: multimodal records are unsupported")
        if "messages" not in row or set(row) - allowed_row_keys:
            raise ValueError(
                f"Row {number}: unsupported agent trajectory record fields"
            )
        if any(not isinstance(row[key], str) for key in annotations if key in row):
            raise ValueError(f"Row {number}: annotations must be strings")
        tools = row.get("tools")
        if tools is not None:
            if not isinstance(tools, list) or any(
                not isinstance(tool, dict)
                or tool.get("type") != "function"
                or not isinstance(tool.get("function"), dict)
                or not isinstance(tool["function"].get("name"), str)
                or not tool["function"]["name"].strip()
                for tool in tools
            ):
                raise ValueError(f"Row {number}: tools must be OpenAI function definitions")
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Row {number}: prompt and assistant trajectory required")
        has_user = False
        has_supervised_assistant = False
        for message in messages:
            if not isinstance(message, dict) or set(message) - allowed_message_keys:
                raise ValueError(f"Row {number}: unsupported message fields")
            role = message.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Row {number}: unsupported message role")
            content = message.get("content", "")
            if content is not None and not isinstance(content, str):
                raise ValueError(f"Row {number}: message content must be a string")
            if "reasoning_content" in message and not isinstance(message["reasoning_content"], str):
                raise ValueError(f"Row {number}: reasoning_content must be a string")
            if "tool_call_id" in message and not isinstance(message["tool_call_id"], str):
                raise ValueError(f"Row {number}: tool_call_id must be a string")
            if "name" in message and not isinstance(message["name"], str):
                raise ValueError(f"Row {number}: message name must be a string")
            tool_calls = message.get("tool_calls")
            if tool_calls is not None:
                if role != "assistant" or not isinstance(tool_calls, list):
                    raise ValueError(f"Row {number}: tool_calls must be a list on assistant messages")
                for call in tool_calls:
                    if (
                        not isinstance(call, dict)
                        or call.get("type") != "function"
                        or not isinstance(call.get("function"), dict)
                        or not isinstance(call["function"].get("name"), str)
                        or not call["function"]["name"].strip()
                    ):
                        raise ValueError(f"Row {number}: invalid assistant tool_call")
                    arguments = call["function"].get("arguments")
                    parsed = parse_json(arguments) if isinstance(arguments, str) else arguments
                    if not isinstance(parsed, dict):
                        raise ValueError(f"Row {number}: tool_call arguments must decode to a JSON object")
            if role == "user":
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"Row {number}: user message must have nonempty text")
                has_user = True
            elif role == "assistant":
                if (isinstance(content, str) and content.strip()) or bool(tool_calls):
                    has_supervised_assistant = True
        if not has_user or not has_supervised_assistant or messages[-1]["role"] != "assistant":
            raise ValueError(f"Row {number}: trajectory must contain user prompt and end with assistant")
        records.append(row)
    if not records:
        raise ValueError("Training data must contain records")
    return records
