"""Text-only SFT/GRPO projections; source annotations never enter optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.json import parse_json


def read_single_token_rows(path: Path, template: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = parse_json(line)
        meta = row.get("meta") if isinstance(row, dict) else None
        if (
            not isinstance(meta, dict)
            or meta.get("template") != template
            or type(meta.get("prompt_tokens")) is not int
            or meta["prompt_tokens"] < 1
            or type(meta.get("label_token_id")) is not int
            or meta["label_token_id"] < 0
            or not isinstance(row.get("prompt"), str)
            or not row["prompt"]
            or not isinstance(row.get("completion"), str)
            or not row["completion"]
        ):
            raise ValueError(
                f"Row {number}: expected single-token SFT row for {template!r}"
            )
        rows.append(row)
    return rows


def tokenize_single_token_rows(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> list[dict[str, Any]]:
    prepared = []
    for number, row in enumerate(rows, 1):
        prompt = row["prompt"]
        completion = row["completion"]
        meta = row["meta"]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        label_ids = tokenizer.encode(completion, add_special_tokens=False)
        if len(prompt_ids) != meta["prompt_tokens"] or label_ids != [
            meta["label_token_id"]
        ]:
            raise ValueError(
                f"Row {number}: rendered tokens differ from the recorded tokens"
            )
        tokens = prompt_ids + label_ids
        if len(tokens) > max_length:
            raise ValueError(f"Row {number}: single-token SFT row exceeds max_length")
        if tokenizer.encode(prompt + completion, add_special_tokens=False) != tokens:
            raise ValueError(f"Row {number}: label token merges with the prompt")
        prepared.append(
            {"input_ids": tokens, "labels": [-100] * len(prompt_ids) + label_ids}
        )
    return prepared


def project_records(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    if method not in ("sft", "grpo"):
        raise ValueError("Unsupported training method")
    return [
        {
            "prompt": row["messages"][:-1],
            **(
                {"completion": row["messages"][-1:]}
                if method == "sft"
                else {"reference": row["messages"][-1]["content"]}
            ),
        }
        for row in rows
    ]


def tokenize_sft(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int,
    *, enable_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    """Pre-tokenize with an explicit final-completion mask; never silently truncate."""
    prepared = []
    template_kwargs: dict[str, bool] = (
        {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    )
    for row in project_records(rows, "sft"):
        prompt = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **template_kwargs,
        )
        full = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
            **template_kwargs,
        )
        if full[: len(prompt)] != prompt:
            raise ValueError(
                "Chat template changes the prompt at the completion boundary"
            )
        if not len(prompt) < len(full) <= max_length:
            raise ValueError(
                "SFT length must include a nonempty completion without truncation"
            )
        prepared.append(
            {
                "input_ids": full,
                "completion_mask": [0] * len(prompt) + [1] * (len(full) - len(prompt)),
            }
        )
    return prepared


def exact_text_reward(
    completions: list[Any], reference: list[str], **kwargs: Any
) -> list[float]:
    """Generic exact-text comparison; no domain-specific scoring or arbitrary imports."""
    if len(completions) != len(reference):
        raise ValueError("Each completion requires one reference")
    rewards = []
    for completion, expected in zip(completions, reference, strict=True):
        if isinstance(completion, list):
            if len(completion) != 1 or completion[0].get("role") != "assistant":
                raise ValueError("Expected one text assistant completion")
            completion = completion[0].get("content")
        if (
            not isinstance(completion, str)
            or not isinstance(expected, str)
            or not expected.strip()
        ):
            raise ValueError("Expected text completion and nonempty reference")
        rewards.append(float(completion.strip() == expected.strip()))
    return rewards
