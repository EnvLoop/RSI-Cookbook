"""Dataset declaration builders, pinned ANS selector checks, and synthetic fixture helpers."""

import base64
from pathlib import Path
import re
import struct
import subprocess
from typing import Any
import zlib

DEFAULT_REPOSITORY = "https://github.com/EnvLoop/RSI-Cookbook"
IDENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ORG_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$")
PIN_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]+$")
COMMIT_40_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_64_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_commit_sha(commit: str) -> str:
    """Validate a lowercase 40-hex Git commit SHA."""
    if not COMMIT_40_RE.fullmatch(commit):
        raise ValueError(f"Expected a full 40-hex lowercase commit SHA, got {commit!r}")
    return commit


def validate_runner_pin(selector: str) -> str:
    """Validate an immutable Runner selector (`org/name@<40-hex-commit>`)."""
    clean = selector.removeprefix("envloop://runners/")
    if not PIN_RE.fullmatch(clean) or len(clean.rsplit("@", 1)[-1]) != 40:
        raise ValueError(f"Runner selector must pin a 40-hex commit: {selector!r}")
    return selector


def validate_recipe_pin(selector: str) -> str:
    """Validate an immutable Recipe selector (`org/name@<64-hex-digest>`)."""
    clean = selector.removeprefix("envloop://recipes/")
    if not PIN_RE.fullmatch(clean) or len(clean.rsplit("@", 1)[-1]) != 64:
        raise ValueError(f"Recipe selector must pin a 64-hex manifest digest: {selector!r}")
    return selector


def git_head_commit(directory: Path) -> str:
    """Return the full HEAD commit SHA for the Git repository containing `directory`."""
    commit = subprocess.check_output(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    return validate_commit_sha(commit)


def build_record_dataset_v1(
    *,
    name: str,
    version: str,
    split_path: str,
    record_format: str = "jsonl",
    split_name: str = "train",
    repository: str = DEFAULT_REPOSITORY,
    commit: str | None = None,
    private: bool = True,
) -> dict[str, Any]:
    """Build an author-side `envloop.dataset/v1` record Dataset declaration dict."""
    if not ORG_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"Dataset name must follow namespace/name format: {name!r}")
    if not IDENTITY_RE.fullmatch(version) or version == "latest" or ".." in version:
        raise ValueError(f"Dataset version must be an explicit version identifier: {version!r}")
    if record_format not in {"jsonl", "openai"}:
        raise ValueError(f"Unsupported record Dataset format: {record_format!r}")
    document: dict[str, Any] = {
        "schema": "envloop.dataset/v1",
        "dataset": {
            "name": name,
            "version": version,
            "type": "record",
            "format": record_format,
        },
        "splits": {split_name: {"path": split_path}},
        "publication": {"private": private},
    }
    if commit is not None:
        document["source"] = {
            "provider": "github",
            "repository": repository,
            "commit": validate_commit_sha(commit),
        }
    return document


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload)
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def make_solid_rgb_png_base64(
    width: int = 256,
    height: int = 256,
    rgb: tuple[int, int, int] = (255, 0, 0),
) -> str:
    """Generate a deterministic solid-color RGB PNG encoded as ASCII base64."""
    if width < 1 or height < 1:
        raise ValueError("PNG width and height must be positive integers")
    red, green, blue = rgb
    if any(channel < 0 or channel > 255 for channel in (red, green, blue)):
        raise ValueError("RGB channels must be in 0..255")
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes((red, green, blue)) * width
    pixels = row * height
    image = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(pixels))
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(image).decode("ascii")
