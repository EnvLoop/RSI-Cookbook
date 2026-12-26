"""Prepare block-based tool transcripts for Qwen's own chat template."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

THINKING_OPTIONS = {"enable_thinking": False, "add_vision_id": False, "preserve_thinking": True}
VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def render_prep(
    messages: Sequence[Mapping[str, Any]],
    *, image: Callable[[str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Restore separators and resolve ordered media for the official template."""
    prepared = []
    for message in messages:
        result = deepcopy(dict(message))
        role, content = result["role"], result["content"]
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported Qwen message role: {role}")
        if content is None and role == "assistant" and result.get("tool_calls"):
            result["content"] = content = ""
        if isinstance(content, list):
            blocks: list[dict[str, Any]] = []
            for block in content:
                if block["type"] == "text" and isinstance(block.get("text"), str):
                    if blocks and blocks[-1]["type"] == "text":
                        separator = "\n\n" if role == "system" else "\n"
                        blocks[-1]["text"] += separator + block["text"]
                    else:
                        blocks.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image" and role in ("tool", "user") and isinstance(block.get("image"), str):
                    blocks.append({"type": "image"} if image is None else image(block["image"]))
                else:
                    raise ValueError(f"Unsupported Qwen {role} content block")
            result["content"] = blocks
        elif not isinstance(content, str):
            raise ValueError(f"Unsupported Qwen {role} content")
        for call in result.get("tool_calls", []):
            function = call["function"]
            arguments = function["arguments"]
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


def render_completion(
    apply_chat_template: Callable[..., str],
    prompt: Sequence[Mapping[str, Any]],
    completion: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]],
    *, image: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Derive the training boundary from the actual inference rendering."""
    if len(completion) != 1 or completion[0].get("role") != "assistant":
        raise ValueError("Qwen tool SFT requires one assistant completion")
    messages = render_prep([*prompt, *completion], image=image)
    options = {**THINKING_OPTIONS, "tools": tools, "tokenize": False}
    prefix = apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
    full = apply_chat_template(messages, add_generation_prompt=False, **options)
    if not full.startswith(prefix) or not full.endswith("<|im_end|>\n"):
        raise ValueError("Qwen training rendering does not match the inference prefix and assistant terminator")
    return prefix, full[len(prefix):-1]


def completion_request(
    row: Mapping[str, Any], image: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat request from the same prepared prefix."""
    messages = render_prep(row["prompt"], image=image)
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call["function"]
            function["arguments"] = compact_json(function["arguments"])
    return {"messages": messages, "tools": row["tools"], "chat_template_kwargs": dict(THINKING_OPTIONS)}
