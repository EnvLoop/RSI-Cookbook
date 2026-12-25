"""Byte-object transport protocol and data models for external Dataset export."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Protocol


class ExportError(RuntimeError):
    """Sanitized public export failure; never carries credentials or signed URLs."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ExportCredentials:
    """In-memory credentials for a single export Trial. Never serialized or logged."""

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)
    extra: Mapping[str, str] = field(default_factory=dict, repr=False)

    def secret_values(self) -> tuple[str, ...]:
        values: list[str] = [self.access_key_id, self.secret_access_key]
        if self.session_token:
            values.append(self.session_token)
        values.extend(v for v in self.extra.values() if v)
        return tuple(v for v in values if v)


@dataclass(frozen=True)
class ExportDestinationConfig:
    """Non-secret destination metadata provided by EnvPlatform."""

    destination_id: str
    provider: str
    bucket: str
    prefix: str = ""
    region: str = ""
    endpoint: str = ""
    addressing_style: str = "virtual"
    part_size_mb: int = 64
    concurrency: int = 4
    allow_insecure_local: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RemoteObjectStat:
    key: str
    size_bytes: int
    sha256: str | None = None
    etag: str | None = None


@dataclass(frozen=True)
class ProbeResult:
    ok: bool
    provider: str
    bucket: str
    prefix: str
    checked_write: bool
    detail: str


@dataclass(frozen=True)
class PutResult:
    key: str
    size_bytes: int
    sha256: str
    etag: str | None = None
    multipart: bool = False


class ExportProvider(Protocol):
    """Extensible storage transport interface for external Dataset export."""

    @property
    def provider_id(self) -> str: ...

    def probe(self, prefix: str = "", *, check_write: bool = False) -> ProbeResult: ...

    def head_object(self, key: str) -> RemoteObjectStat | None: ...

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        sha256: str | None = None,
    ) -> PutResult: ...

    def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        size_bytes: int,
        sha256: str,
        content_type: str = "application/octet-stream",
    ) -> PutResult: ...

    def delete_object(self, key: str) -> None: ...
