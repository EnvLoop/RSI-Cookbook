"""Publish saved candidates through the public CLI in a narrow worker environment."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..utils.fs import safe_tree
from ..utils.json import read_json
from ..utils.process import child_environment, run_process

CONNECTION = (
    "ENVLOOP_BASE_URL",
    "ENVLOOP_API_KEY",
    "ENVLOOP_WORKSPACE_ID",
    "ENVLOOP_PROJECT_ID",
)


def publication_environment(
    private: Path, ambient: Mapping[str, str]
) -> dict[str, str]:
    """Credentials reach only the short-lived CLI process, never installers or TRL."""
    if any(not ambient.get(name) for name in CONNECTION):
        raise ValueError("Missing worker publication credential or connection scope")
    env = child_environment(private, ambient)
    env.pop("PYTHONPATH", None)
    env.update({name: ambient[name] for name in CONNECTION})
    home = private / "cli-home"
    home.mkdir(mode=0o700, exist_ok=True)
    env["ENVLOOP_HOME"] = str(home)
    return env


def validated_result(value: Any) -> dict[str, Any]:
    """Keep the publisher's ValueError boundary while using the public ANS contract."""
    from envhub.ans.proto.errors import InvalidManifest
    from envhub.jobs.types import validate_train_result

    try:
        return validate_train_result(value)
    except InvalidManifest as error:
        raise ValueError("Invalid training result") from error


def publish(
    output: Path, executable: Path | Sequence[str], private: Path, ambient: Mapping[str, str],
    *, tags: Mapping[str, str] | None = None, committed: Path | None = None,
    in_progress: bool = False,
) -> None:
    """Require a complete set of committed receipts before exposing ABI success."""
    model_tags: dict[str, str] = {}
    if tags is not None:
        from envhub.ans.proto.errors import InvalidRecord
        from envhub.ans.proto.tags import validate_model_tags

        try:
            model_tags = validate_model_tags(tags)
        except InvalidRecord as error:
            raise ValueError("Invalid checkpoint model tags") from error

    env = publication_environment(private, ambient)
    result = validated_result(read_json(output / "train-result.json"))
    if in_progress:
        if (
            len(result["checkpoints"]) != 1
            or result["steps"] != result["checkpoints"][0]["step"]
            or committed is not None
            or tags is not None
        ):
            raise ValueError("An in-progress publication requires one new checkpoint")
    else:
        success = read_json(output / "training-receipt.json")
        if not isinstance(success, dict) or success.get("status") != "succeeded":
            raise ValueError("Successful measured training receipt required")
    if not result["checkpoints"]:
        raise ValueError("Saved checkpoint candidates required")
    for item in result["checkpoints"]:
        target = safe_tree(output / item["directory"])
        valid_name = (
            item["name"] == f"checkpoint-{item['step']}"
            or (item.get("kind") == "training" and item["name"] == f"training-state-{item['step']}")
        )
        if (
            not target.is_relative_to(output)
            or target == output
            or not valid_name
            or "published" in item
            or not any(path.is_file() for path in target.rglob("*"))
        ):
            raise ValueError("Missing or invalid saved checkpoint candidate")
    command = [str(executable)] if isinstance(executable, Path) else list(executable)
    if not command:
        raise ValueError("Public Checkpoint CLI command is required")
    # Keep one owned subprocess scope and one timeout for the whole publication,
    # with a separate receipt for every immutable saved checkpoint.
    if committed is None:
        response = upload(output, command, private, env, result, model_tags)
    else:
        envelopes = []
        for item in result["checkpoints"]:
            staged = committed / item["name"]
            if not (staged / "committed").is_file():
                raise ValueError("Missing per-step checkpoint publication acknowledgement")
            receipt = read_json(staged / "checkpoint-publication.json")
            if not isinstance(receipt, dict) or not isinstance(receipt.get("checkpoints"), list) or len(receipt["checkpoints"]) != 1:
                raise ValueError("Missing per-step checkpoint publication receipt")
            envelopes.append(receipt["checkpoints"][0])
        response = {"checkpoints": envelopes}
    confirm(output, result, response, tags, model_tags, in_progress=in_progress)


def upload(
    output: Path, command: Sequence[str], private: Path, env: Mapping[str, str],
    result: dict[str, Any], model_tags: Mapping[str, str],
) -> dict[str, Any]:
    receipts = private / "publication-receipts"
    receipts.mkdir(mode=0o700)
    run_process(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import pathlib, re, subprocess, sys, tempfile, time\n"
            "root = pathlib.Path(sys.argv[1])\n"
            "count = int(sys.argv[2])\n"
            "for number, name in enumerate(sys.argv[3:3+count]):\n"
            "    for attempt in range(3):\n"
            "        with (root / str(number)).open('wb') as output, tempfile.TemporaryFile() as errors:\n"
            "            child = subprocess.run([*sys.argv[3+count:], '--checkpoint-name', name], "
            "stdout=output, stderr=errors, check=False)\n"
            "            errors.seek(0)\n"
            "            stderr = errors.read()\n"
            "        sys.stderr.buffer.write(stderr)\n"
            "        sys.stderr.buffer.flush()\n"
            "        if not child.returncode:\n"
            "            break\n"
            "        if attempt == 2 or not re.search(rb'^Error: (?:REQUEST_TIMEOUT|NETWORK_ERROR|RESPONSE_INTERRUPTED)\\s*$', stderr, re.M):\n"
            "            sys.exit(child.returncode)\n"
            "        time.sleep(2 ** attempt)\n",
            str(receipts),
            str(len(result["checkpoints"])),
            *(item["name"] for item in result["checkpoints"]),
            *command,
            "checkpoint",
            "create",
            "--result",
            str(output / "train-result.json"),
            "--directory",
            str(output),
            *(["--tags", json.dumps(model_tags, ensure_ascii=False, allow_nan=False)] if model_tags else []),
            "--wait",
            "--json",
        ],
        cwd=private,
        env=env,
        log=output / "publication-cli.log",
        timeout=3600,
    )
    return {"checkpoints": [
        read_json(receipts / str(index)) for index in range(len(result["checkpoints"]))
    ]}


def confirm(
    output: Path, result: dict[str, Any], response: dict[str, Any],
    tags: Mapping[str, str] | None, model_tags: Mapping[str, str], *, in_progress: bool,
) -> None:
    from envhub.ans import ModelRef, parse_uri
    from envhub.ans.proto.manifests import manifest_digest, validate_manifest

    identities: set[str] = set()
    revision: tuple[str, str, str] | None = None
    for item, envelope in zip(result["checkpoints"], response["checkpoints"], strict=True):
        asset = envelope.get("asset") if isinstance(envelope, dict) else None
        if (not isinstance(asset, dict) or asset.get("status") != "ready"
                or asset.get("type") != "checkpoint" or not isinstance(asset.get("asset_id"), str)):
            raise ValueError("Missing complete durable worker publication receipt")
        operation = envelope.get("operation")
        if tags is not None and operation is not None and (
                not isinstance(operation, dict) or operation.get("status") != "succeeded"):
            raise ValueError("Incomplete checkpoint model tags publication operation")
        # Same order as the public CLI: typed records keep tags in details, which is
        # authoritative when present; top-level tags are only the legacy fallback.
        details = asset.get("details")
        saved_tags = (details["tags"] if isinstance(details, dict) and "tags" in details
                      else asset.get("tags", {}))
        if model_tags and (not isinstance(saved_tags, dict)
                           or any(saved_tags.get(key) != value for key, value in model_tags.items())):
            raise ValueError("Publication receipt differs from requested model tags")
        receipt = asset.get("details")
        if (
            not isinstance(receipt, dict)
            or receipt.get("durable") is not True
            or receipt.get("upload_actor") != "worker"
            or receipt.get("verification") != "declared"
            or not isinstance(asset.get("manifest_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", asset["manifest_sha256"])
        ):
            raise ValueError(
                "Publication receipt differs from saved checkpoint candidate"
            )
        target = safe_tree(output / item["directory"])
        manifest = receipt.get("manifest")
        if manifest is not None:
            manifest = validate_manifest(manifest)
            metadata = manifest.get("metadata", {})
            producer = manifest.get("producer", {})
            if (
                manifest["kind"] != "checkpoint"
                or manifest_digest(manifest) != asset["manifest_sha256"]
                or metadata.get("verification") != "declared"
                or metadata.get("checkpoint") != {"step": item["step"], "kind": item["kind"]}
                or metadata.get("lineage") != {"base_model": item["model"], "base_revision": item["model_revision"]}
                or not producer.get("job_id") or not producer.get("trial_id")
                or producer != {"job_id": receipt.get("job_id"), "trial_id": receipt.get("trial_id")}
            ):
                raise ValueError("Publication manifest differs from saved checkpoint candidate")
            actual = []
            for path in sorted(target.rglob("*")):
                if path.is_file():
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    actual.append({"path": path.relative_to(target).as_posix(), "size": path.stat().st_size,
                                   "sha256": digest})
            if manifest["files"] != actual:
                raise ValueError("Publication manifest differs from saved checkpoint files")
            observed = {entry["path"]: entry for entry in manifest["files"]}
        else:
            if any(receipt.get(key) != value for key, value in item.items() if key != "name"):
                raise ValueError("Publication receipt differs from saved checkpoint candidate")
            observed = receipt.get("files")
        files = {
            path.relative_to(target).as_posix(): path.stat().st_size
            for path in target.rglob("*")
            if path.is_file()
        }
        if (
            not isinstance(observed, dict)
            or set(observed) != set(files)
            or type(receipt.get("size_bytes")) is not int
            or receipt["size_bytes"] != sum(files.values())
            or any(
                not isinstance(observed[name], dict)
                or type(observed[name].get("size")) is not int
                or observed[name]["size"] != size
                for name, size in files.items()
            )
        ):
            raise ValueError("Publication receipt differs from saved checkpoint files")
        reference = parse_uri(asset.get("uri"))
        if (
            not isinstance(reference, ModelRef)
            or reference.uri != asset["uri"]
            or reference.checkpoint != item["name"]
            or reference.uri in identities
        ):
            raise ValueError("Publication receipt has invalid checkpoint identity")
        current = (reference.namespace, reference.name, reference.revision)
        if revision is not None and current != revision:
            raise ValueError("Publication receipts disagree on target model revision")
        revision = current
        identities.add(reference.uri)
        item["published"] = {"uri": asset["uri"], "data_id": asset["asset_id"],
                             "manifest_sha256": asset["manifest_sha256"]}
    # Includes validation of the committed data_id and the complete published schema.
    result = validated_result(result)
    if (output / "result.json").exists() or (
        output / "checkpoint-publication.json"
    ).exists():
        raise ValueError("Publication output replay is forbidden")
    if in_progress:
        with (output / "checkpoint-publication.json").open("x") as stream:
            json.dump(response, stream, sort_keys=True, allow_nan=False)
        return
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode()) > 65536:
        raise ValueError("Published training result exceeds protocol limit")
    pending = output / ".train-result-published.json"
    pending.write_text(encoded, encoding="utf-8")
    pending.replace(output / "train-result.json")
    with (output / "checkpoint-publication.json").open("x") as stream:
        json.dump(response, stream, sort_keys=True, allow_nan=False)
    # Atomic final success is last, after every durable receipt was validated.
    (output / "training-receipt.json").replace(output / "result.json")


if __name__ == "__main__":
    import os
    import sys

    publish(
        Path(sys.argv[1]), Path(sys.executable).with_name("el"), Path.cwd(), os.environ
    )
