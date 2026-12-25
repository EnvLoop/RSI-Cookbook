"""Normalize ordered image-text SFT records and decode locally supplied images."""

from __future__ import annotations

import base64
import importlib
import io
from pathlib import Path
from typing import Any, TypedDict

from ..utils.fs import safe_path
from ..utils.json import parse_json


class VLMRecord(TypedDict):
    images: list[str]
    prompt: list[dict[str, Any]]
    completion: list[dict[str, Any]]


def normalize_messages(value: Any, field: str, text_role: str) -> list[dict[str, Any]]:
    if isinstance(value, str) and value.strip():
        return [{"role": text_role, "content": [{"type": "text", "text": value}]}]
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be text or a non-empty message list")
    messages = []
    for message in value:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(f"{field} messages require role and content")
        role, content = message["role"], message["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Invalid {field} message role: {role!r}")
        if isinstance(content, str) and content.strip():
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list) or not content:
            raise ValueError(
                f"{field} message content must be text or a non-empty block list"
            )
        for block in content:
            if isinstance(block, dict):
                if block == {"type": "image"} and field == "prompt" and role == "user":
                    continue
                if (
                    set(block) == {"type", "text"}
                    and block["type"] == "text"
                    and isinstance(block["text"], str)
                    and block["text"]
                ):
                    continue
            raise ValueError(
                f"Invalid {field} block. Use text or a user image placeholder"
            )
        messages.append({"role": role, "content": content})
    return messages


def normalize_record(row: Any) -> VLMRecord:
    if not isinstance(row, dict) or set(row) not in (
        {"images", "prompt", "completion"},
        {"image_base64", "prompt", "completion"},
    ):
        raise ValueError(
            "Expected images, prompt and completion (or legacy image_base64)"
        )
    images = row["images"] if "images" in row else [row["image_base64"]]
    if (
        not isinstance(images, list)
        or not images
        or any(not isinstance(image, str) or not image.strip() for image in images)
    ):
        raise ValueError("images must contain at least one base64 image string")
    prompt = normalize_messages(row["prompt"], "prompt", "user")
    completion = normalize_messages(row["completion"], "completion", "assistant")
    if len(completion) != 1 or completion[0]["role"] != "assistant":
        raise ValueError("completion must be one assistant text message")
    first_user = next(
        (message for message in prompt if message["role"] == "user"), None
    )
    if first_user is None:
        raise ValueError("prompt must include a user message")
    placeholders = sum(
        block["type"] == "image" for message in prompt for block in message["content"]
    )
    if placeholders == 0:
        first_user["content"] = [
            *({"type": "image"} for _ in images),
            *first_user["content"],
        ]
    elif placeholders != len(images):
        raise ValueError(
            f"Received {len(images)} images for {placeholders} image placeholders"
        )
    return {"images": images, "prompt": prompt, "completion": completion}


def training_row(record: VLMRecord) -> dict[str, Any]:
    image_module = importlib.import_module("PIL.Image")
    images = []
    for encoded in record["images"]:
        raw = base64.b64decode(encoded, validate=True)
        with image_module.open(io.BytesIO(raw)) as source:
            if source.width * source.height > 16_000_000:
                raise ValueError("Training image exceeds 16,000,000 decoded pixels")
            images.append(source.convert("RGB"))
    return {**record, "images": images}


def read_records(path: Path) -> list[VLMRecord]:
    rows = []
    with safe_path(path).open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, 1):
            try:
                rows.append(normalize_record(parse_json(line)))
            except ValueError as error:
                raise ValueError(
                    f"{path.name} line {line_number}: {error}"
                ) from error
    if not rows:
        raise ValueError("VLM SFT requires at least one training record")
    return rows
