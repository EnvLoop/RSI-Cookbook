"""Stream original tool traces into the Qwen3.8 Swift training encoder."""

from __future__ import annotations

import hashlib
import importlib
import re
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..data.qwen_tool_chat import VISION_PLACEHOLDER, compact_json, render_completion
from ..utils.fs import safe_path
from ..utils.json import parse_json

CHANNEL = "envloop-qwen-tool-sft:"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def native_trace_split(path: Path) -> bool:
    with path.open(encoding="utf-8") as stream:
        first = next((parse_json(line) for line in stream if line.strip()), None)
    return isinstance(first, dict) and {"prompt", "completion", "tools", "images"} <= first.keys()


def unpack_images(records: Path, directory: Path) -> dict[str, str]:
    directory.mkdir(exist_ok=True)
    paths = {}
    for shard in sorted(records.parent.glob("*.tar")):
        if not re.fullmatch(r"shard-\d{5}\.tar", shard.name):
            raise ValueError("Unexpected Qwen PNG shard name")
        with tarfile.open(safe_path(shard), "r:") as archive:
            for member in archive:
                if not member.isfile() or not re.fullmatch(r"[0-9a-f]{64}\.png", member.name):
                    raise ValueError(f"Unexpected PNG member in {shard.name}")
                ref = f"images/{shard.name}#{member.name}"
                stream = archive.extractfile(member)
                if stream is None or ref in paths:
                    raise ValueError(f"Missing or duplicate PNG member in {shard.name}")
                with stream:
                    raw = stream.read()
                if not raw.startswith(PNG_SIGNATURE) or hashlib.sha256(raw).hexdigest() != member.name[:-4]:
                    raise ValueError(f"PNG checksum mismatch in {shard.name}")
                target = directory / member.name
                if not target.exists():
                    target.write_bytes(raw)
                paths[ref] = str(target)
    return paths


def training_row(
    row: Mapping[str, Any], images: Mapping[str, str], apply_chat_template: Callable[..., str],
    *, encode_text: Callable[[str], list[int]] | None = None, max_length: int | None = None,
) -> dict[str, Any]:
    paths = []
    seen = []

    def image(ref: str) -> dict[str, Any]:
        if ref not in images:
            raise ValueError("Qwen trace refers to an undeclared PNG")
        seen.append(ref)
        paths.append(images[ref])
        return {"type": "image"}

    prefix, answer = render_completion(apply_chat_template, row["prompt"], row["completion"], row["tools"], image=image)
    if seen != row["images"] or prefix.count(VISION_PLACEHOLDER) != len(paths) or "<image>" in prefix + answer:
        raise ValueError("Qwen image positions or references do not match the original trace")
    if encode_text is not None:
        if seen or row.get("images") != []:
            raise ValueError("Text tool traces cannot reference images")
        prompt = len(encode_text(prefix))
        loss = len(encode_text(answer))
        total = prompt + loss + len(encode_text("\n"))
    else:
        tokens, loss = row["tokens"], row["meta"]["loss_tokens"]
        prompt, total = tokens["input"], tokens["total"]
    if (any(type(value) is not int for value in (prompt, loss, total))
            or prompt <= 0 or loss <= 0 or total != prompt + loss + 1):
        raise ValueError("Invalid Qwen prompt and completion token counts")
    if max_length is not None and total > max_length:
        raise ValueError(f"Qwen trace requires {total} tokens, above max_length={max_length}")
    return {
        "messages": [
            {"role": "user", "content": prefix.replace(VISION_PLACEHOLDER, "<image>")},
            {"role": "assistant", "content": answer},
        ],
        "images": paths,
        "channel": f"{CHANNEL}{prompt}:{loss}:{total}",
    }


def prepare_bundles(bundles: Mapping[str, str], model: Path, work: Path, *, max_length: int) -> dict[str, int]:
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    counts = {}
    for name, source in bundles.items():
        if name not in ("train", "eval"):
            raise ValueError("Unexpected Swift Dataset split")
        records = safe_path(Path(source))
        images = unpack_images(records, work / "trace-images")

        def encode_text(text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False)

        count = 0
        with records.open(encoding="utf-8") as stream, (work / f"{name}.jsonl").open("x", encoding="utf-8") as out:
            for count, line in enumerate(stream, 1):
                try:
                    projected = training_row(
                        parse_json(line), images, tokenizer.apply_chat_template,
                        encode_text=None if images else encode_text, max_length=max_length,
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Cannot render Qwen {name} row {count}: {error}") from error
                out.write(compact_json(projected) + "\n")
        if count == 0:
            raise ValueError(f"Empty Swift Dataset split: {name}")
        counts[name] = count
    return counts


def configure_template(template: Any) -> None:
    encode = template.encode

    def encode_checked(row: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        channel = row.get("channel") if isinstance(row, dict) else None
        if not isinstance(channel, str) or not channel.startswith(CHANNEL):
            raise ValueError("Missing Qwen SFT mask metadata")
        prompt, loss, total = map(int, channel.removeprefix(CHANNEL).split(":"))
        encoded = encode(row, *args, **kwargs)
        ids, labels = encoded.get("input_ids"), encoded.get("labels")
        if (not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != total or len(labels) != total
                or labels[:prompt] != [-100] * prompt or labels[prompt:prompt + loss] != ids[prompt:prompt + loss]
                or labels[prompt + loss:] != [-100]):
            raise ValueError(f"Qwen processor differs from declared prompt={prompt}, loss={loss}, total={total} tokens")
        encoded.pop("channel", None)
        return encoded

    def prepare(inputs: Any) -> None:
        if [message["role"] for message in inputs.messages] != ["user", "assistant"]:
            raise ValueError("Expected pre-rendered Qwen prompt and completion")

    def encode_parts(inputs: Any) -> tuple[list[str], list[float], int]:
        prompt, answer = (message["content"] for message in inputs.messages)
        return [prompt, answer, "\n"], [0.0, 1.0, 0.0], 2

    template.encode = encode_checked
    template._swift_prepare_inputs = prepare
    template._swift_encode = encode_parts
