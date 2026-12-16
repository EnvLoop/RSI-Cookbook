"""Prepare block-based tool transcripts and OpenAI-compatible replay requests for Qwen chat templates."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import json
from typing import Any

THINKING_OPTIONS: dict[str, bool] = {
    "enable_thinking": False,
    "add_vision_id": False,
    "preserve_thinking": True,
}


def compact_json(value: Any) -> str:
    """Serialize `value` into compact strict JSON without NaN or Infinity."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def render_prep(
    messages: Sequence[Mapping[str, Any]],
    *,
    image: Callable[[str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Restore block separators and resolve ordered media for Qwen chat templates."""
    prepared: list[dict[str, Any]] = []
    for message in messages:
        result: dict[str, Any] = deepcopy(dict(message))
        role = result["role"]
        content = result["content"]
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported Qwen message role: {role}")
        if content is None and role == "assistant" and result.get("tool_calls"):
            result["content"] = content = ""
        if isinstance(content, list):
            blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    raise ValueError(f"Unsupported Qwen {role} content block")
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    text_val = block["text"]
                    if blocks and blocks[-1]["type"] == "text":
                        separator = "\n\n" if role == "system" else "\n"
                        blocks[-1]["text"] = str(blocks[-1]["text"]) + separator + text_val
                    else:
                        blocks.append({"type": "text", "text": text_val})
                elif block.get("type") == "image" and role in ("tool", "user") and isinstance(block.get("image"), str):
                    blocks.append({"type": "image"} if image is None else image(block["image"]))
                else:
                    raise ValueError(f"Unsupported Qwen {role} content block")
            result["content"] = blocks
        elif not isinstance(content, str):
            raise ValueError(f"Unsupported Qwen {role} content")
        tool_calls = result.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                    raise ValueError("Invalid Qwen tool call entry")
                function = call["function"]
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Qwen tool arguments must be a JSON object")
                function["arguments"] = {
                    name: value if isinstance(value, str) else compact_json(value)
                    for name, value in arguments.items()
                }
        prepared.append(result)
    return prepared


def completion_request(
    row: Mapping[str, Any],
    image: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion replay request from a Qwen validation row."""
    prompt = row["prompt"]
    if not isinstance(prompt, Sequence):
        raise ValueError("Expected sequence prompt in Qwen row")
    messages = render_prep(prompt, image=image)
    for message in messages:
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, dict) and isinstance(call.get("function"), dict):
                    function = call["function"]
                    function["arguments"] = compact_json(function["arguments"])
    return {
        "messages": messages,
        "tools": row["tools"],
        "chat_template_kwargs": dict(THINKING_OPTIONS),
    }
