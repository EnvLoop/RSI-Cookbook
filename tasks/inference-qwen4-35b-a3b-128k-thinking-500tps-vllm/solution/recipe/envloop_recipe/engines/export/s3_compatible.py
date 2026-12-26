"""Pure-stdlib AWS SigV4 S3-compatible export transport (TOS, OSS, COS, S3/R2/MinIO)."""

from __future__ import annotations

import datetime
import hashlib
import hmac
import http.client
import ipaddress
import re
import socket
import ssl
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from typing import BinaryIO

from .provider import (
    ExportCredentials,
    ExportDestinationConfig,
    ExportError,
    ProbeResult,
    PutResult,
    RemoteObjectStat,
)

_MIN_PART_BYTES = 5 * 1024 * 1024
_MAX_PARTS = 10_000
_READ_CHUNK_BYTES = 1024 * 1024
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUSES = frozenset({401, 403})


def _quote_s3_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/-_.~")


def _quote_query_component(value: str) -> str:
    return urllib.parse.quote(value, safe="-_.~")


def _is_blocked_ip(raw_ip: str) -> bool:
    addr = ipaddress.ip_address(raw_ip)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_endpoint_url(
    endpoint: str,
    *,
    allow_insecure_local: bool = False,
    resolve_host: Callable[[str], list[str]] | None = None,
) -> urllib.parse.SplitResult:
    """Validate target endpoint URL and block SSRF to private/loopback/metadata IPs."""
    parsed = urllib.parse.urlsplit(endpoint.strip())
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ExportError("EXPORT_ENDPOINT_NOT_ALLOWED", "Invalid destination endpoint URL.")

    host = parsed.hostname.lower()
    if allow_insecure_local and host in ("127.0.0.1", "::1", "localhost"):
        if parsed.scheme not in ("http", "https"):
            raise ExportError("EXPORT_ENDPOINT_NOT_ALLOWED", "Local endpoint must use http or https.")
        return parsed

    if parsed.scheme != "https":
        raise ExportError("EXPORT_ENDPOINT_NOT_ALLOWED", "Destination endpoint must use HTTPS.")

    # Reject literal private/loopback/metadata IP addresses immediately.
    try:
        if _is_blocked_ip(host):
            raise ExportError("EXPORT_ENDPOINT_NOT_ALLOWED", "Destination host IP is not allowed.")
    except ValueError:
        pass

    # Resolve hostname and reject any private/link-local/loopback/metadata address.
    resolver = resolve_host or _resolve_ips
    try:
        ips = resolver(host)
    except OSError:
        raise ExportError("EXPORT_TARGET_UNREACHABLE", f"Cannot resolve destination host: {host}") from None
    if not ips:
        raise ExportError("EXPORT_TARGET_UNREACHABLE", f"Destination host resolved to no addresses: {host}")
    for ip in ips:
        if _is_blocked_ip(ip):
            raise ExportError("EXPORT_ENDPOINT_NOT_ALLOWED", "Destination host resolves to a restricted network address.")
    return parsed


def _resolve_ips(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    seen: list[str] = []
    for info in infos:
        sockaddr = info[4]
        ip = str(sockaddr[0])
        if ip not in seen:
            seen.append(ip)
    return seen


def _validate_object_key(key: str) -> str:
    clean = key.lstrip("/")
    if not clean or len(clean) > 1024 or "\\" in clean:
        raise ExportError("INVALID_EXPORT_KEY", "Invalid destination object key.")
    parts = clean.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ExportError("INVALID_EXPORT_KEY", "Destination object key contains unsafe path segments.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise ExportError("INVALID_EXPORT_KEY", "Destination object key contains control characters.")
    return clean


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(signing_secret: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(("AWS4" + signing_secret).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def sign_v4_headers(
    *,
    method: str,
    host_header: str,
    canonical_uri: str,
    query: Mapping[str, str],
    headers: Mapping[str, str],
    payload_sha256: str,
    credentials: ExportCredentials,
    region: str,
    now: datetime.datetime | None = None,
) -> dict[str, str]:
    """Compute AWS Signature Version 4 headers for S3-compatible requests."""
    ts = now or datetime.datetime.now(datetime.timezone.utc)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = ts.strftime("%Y%m%d")

    all_headers: dict[str, str] = {k.lower(): v.strip() for k, v in headers.items()}
    all_headers["host"] = host_header
    all_headers["x-amz-date"] = amz_date
    all_headers["x-amz-content-sha256"] = payload_sha256
    if credentials.session_token:
        all_headers["x-amz-security-token"] = credentials.session_token

    sorted_keys = sorted(all_headers)
    canonical_headers = "".join(f"{k}:{all_headers[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    canonical_query = "&".join(
        f"{_quote_query_component(k)}={_quote_query_component(query[k])}"
        for k in sorted(query)
    )

    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_sha256,
        ]
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    signature = hmac.new(
        _signing_key(credentials.secret_access_key, date_stamp, region),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    all_headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={credentials.access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return all_headers


class S3CompatibleExportProvider:
    """Reusable S3v4 object export provider supporting TOS, OSS, COS, and generic S3."""

    def __init__(
        self,
        config: ExportDestinationConfig,
        credentials: ExportCredentials,
        *,
        connect_timeout: float = 10.0,
        read_timeout: float = 120.0,
        max_attempts: int = 3,
        resolve_host: Callable[[str], list[str]] | None = None,
    ) -> None:
        if not config.bucket or not _BUCKET_RE.fullmatch(config.bucket):
            raise ExportError("INVALID_EXPORT_DESTINATION", "Invalid destination bucket name.")
        if not config.region.strip():
            raise ExportError("INVALID_EXPORT_DESTINATION", "Destination region is required.")
        if config.addressing_style not in ("virtual", "path"):
            raise ExportError("INVALID_EXPORT_DESTINATION", "addressing_style must be 'virtual' or 'path'.")
        if not credentials.access_key_id.strip() or not credentials.secret_access_key.strip():
            raise ExportError("INVALID_EXPORT_CREDENTIALS", "Destination access credentials are required.")

        self._parsed = validate_endpoint_url(
            config.endpoint,
            allow_insecure_local=config.allow_insecure_local,
            resolve_host=resolve_host,
        )
        self._config = config
        self._credentials = credentials
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._max_attempts = max(1, max_attempts)
        self._part_size_bytes = max(_MIN_PART_BYTES, config.part_size_mb * 1024 * 1024)
        self._ssl_context = ssl.create_default_context() if self._parsed.scheme == "https" else None

    @property
    def provider_id(self) -> str:
        return self._config.provider

    def _target_address(self, key: str) -> tuple[str, int, str, str]:
        """Return (connect_host, port, Host header, canonical_uri)."""
        base_host = self._parsed.hostname or ""
        port = self._parsed.port or (443 if self._parsed.scheme == "https" else 80)
        default_port = 443 if self._parsed.scheme == "https" else 80

        if self._config.addressing_style == "virtual":
            connect_host = f"{self._config.bucket}.{base_host}"
            canonical_uri = "/" + _quote_s3_path(key) if key else "/"
        else:
            connect_host = base_host
            if key:
                canonical_uri = f"/{_quote_s3_path(self._config.bucket)}/{_quote_s3_path(key)}"
            else:
                canonical_uri = f"/{_quote_s3_path(self._config.bucket)}"

        host_header = connect_host if port == default_port else f"{connect_host}:{port}"
        return connect_host, port, host_header, canonical_uri

    def _request(
        self,
        method: str,
        key: str,
        *,
        query: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> tuple[int, dict[str, str], bytes]:
        query_map = dict(query or {})
        connect_host, port, host_header, canonical_uri = self._target_address(key)
        payload_sha256 = hashlib.sha256(body).hexdigest()

        req_headers = dict(headers or {})
        if body or method.upper() in ("PUT", "POST"):
            req_headers["content-length"] = str(len(body))

        query_string = "&".join(
            f"{_quote_query_component(k)}={_quote_query_component(query_map[k])}"
            for k in sorted(query_map)
        )
        request_target = f"{canonical_uri}?{query_string}" if query_string else canonical_uri

        last_error: ExportError | None = None
        for attempt in range(1, self._max_attempts + 1):
            signed = sign_v4_headers(
                method=method,
                host_header=host_header,
                canonical_uri=canonical_uri,
                query=query_map,
                headers=req_headers,
                payload_sha256=payload_sha256,
                credentials=self._credentials,
                region=self._config.region,
            )
            conn: http.client.HTTPConnection | None = None
            try:
                if self._parsed.scheme == "https":
                    conn = http.client.HTTPSConnection(
                        connect_host,
                        port,
                        timeout=self._connect_timeout,
                        context=self._ssl_context,
                    )
                else:
                    conn = http.client.HTTPConnection(connect_host, port, timeout=self._connect_timeout)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.settimeout(self._read_timeout)
                conn.request(method.upper(), request_target, body=body, headers=signed)
                resp = conn.getresponse()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                resp_body = resp.read() if method.upper() != "HEAD" else b""
                status = resp.status
            except (OSError, http.client.HTTPException) as exc:
                last_error = ExportError("EXPORT_TARGET_UNREACHABLE", f"Destination I/O failed: {type(exc).__name__}")
                if attempt < self._max_attempts:
                    time.sleep(min(2.0 ** (attempt - 1), 8.0))
                    continue
                raise last_error from None
            finally:
                if conn is not None:
                    conn.close()

            if status in _AUTH_STATUSES:
                raise ExportError("EXPORT_AUTH_FAILED", f"Destination rejected credentials (HTTP {status}).")
            if status in _RETRY_STATUSES and attempt < self._max_attempts:
                time.sleep(min(2.0 ** (attempt - 1), 8.0))
                continue
            return status, resp_headers, resp_body

        assert last_error is not None
        raise last_error

    def head_object(self, key: str) -> RemoteObjectStat | None:
        clean = _validate_object_key(key)
        status, headers, _ = self._request("HEAD", clean)
        if status == 404:
            return None
        if status != 200:
            raise ExportError("EXPORT_IO_ERROR", f"Unexpected HTTP {status} inspecting destination object.")
        raw_len = headers.get("content-length", "0")
        try:
            size_bytes = int(raw_len)
        except ValueError:
            size_bytes = 0
        sha256 = headers.get("x-amz-meta-sha256")
        if sha256 is not None and not _SHA256_RE.fullmatch(sha256):
            sha256 = None
        etag = headers.get("etag")
        return RemoteObjectStat(
            key=clean,
            size_bytes=size_bytes,
            sha256=sha256,
            etag=etag.strip('"') if etag else None,
        )

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        sha256: str | None = None,
    ) -> PutResult:
        clean = _validate_object_key(key)
        actual_sha = hashlib.sha256(data).hexdigest()
        if sha256 is not None and actual_sha != sha256:
            raise ExportError("EXPORT_DIGEST_MISMATCH", f"Source digest mismatch for {clean}.")
        status, headers, _ = self._request(
            "PUT",
            clean,
            headers={
                "content-type": content_type,
                "x-amz-meta-sha256": actual_sha,
            },
            body=data,
        )
        if status not in (200, 201):
            raise ExportError("EXPORT_IO_ERROR", f"Destination rejected upload (HTTP {status}).")
        etag = headers.get("etag")
        return PutResult(
            key=clean,
            size_bytes=len(data),
            sha256=actual_sha,
            etag=etag.strip('"') if etag else None,
            multipart=False,
        )

    def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        size_bytes: int,
        sha256: str,
        content_type: str = "application/octet-stream",
    ) -> PutResult:
        clean = _validate_object_key(key)
        if size_bytes < 0 or not _SHA256_RE.fullmatch(sha256):
            raise ExportError("INVALID_EXPORT_INPUT", "Invalid source size or SHA-256.")

        if size_bytes <= self._part_size_bytes:
            buf = bytearray()
            hasher = hashlib.sha256()
            while chunk := stream.read(_READ_CHUNK_BYTES):
                buf.extend(chunk)
                hasher.update(chunk)
                if len(buf) > size_bytes:
                    raise ExportError("EXPORT_SIZE_MISMATCH", f"Source stream exceeded expected size for {clean}.")
            if len(buf) != size_bytes:
                raise ExportError("EXPORT_SIZE_MISMATCH", f"Source stream ended early for {clean}.")
            if hasher.hexdigest() != sha256:
                raise ExportError("EXPORT_DIGEST_MISMATCH", f"Source SHA-256 mismatch for {clean}.")
            return self.put_bytes(clean, bytes(buf), content_type=content_type, sha256=sha256)

        return self._multipart_upload(
            clean,
            stream,
            size_bytes=size_bytes,
            expected_sha256=sha256,
            content_type=content_type,
        )

    def _multipart_upload(
        self,
        key: str,
        stream: BinaryIO,
        *,
        size_bytes: int,
        expected_sha256: str,
        content_type: str,
    ) -> PutResult:
        part_size = self._part_size_bytes
        if (size_bytes + part_size - 1) // part_size > _MAX_PARTS:
            part_size = (size_bytes + _MAX_PARTS - 1) // _MAX_PARTS

        status, _, body = self._request(
            "POST",
            key,
            query={"uploads": ""},
            headers={
                "content-type": content_type,
                "x-amz-meta-sha256": expected_sha256,
            },
        )
        if status != 200:
            raise ExportError("EXPORT_IO_ERROR", f"Failed to initiate multipart upload (HTTP {status}).")
        upload_id = _extract_xml_text(body, "UploadId")
        if not upload_id:
            raise ExportError("EXPORT_IO_ERROR", "Multipart upload response missing UploadId.")

        parts: list[tuple[int, str]] = []
        hasher = hashlib.sha256()
        total_read = 0
        part_number = 0
        try:
            while True:
                chunk = _read_exact_up_to(stream, part_size)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > size_bytes:
                    raise ExportError("EXPORT_SIZE_MISMATCH", f"Source stream exceeded expected size for {key}.")
                hasher.update(chunk)
                part_number += 1
                p_status, p_headers, _ = self._request(
                    "PUT",
                    key,
                    query={"partNumber": str(part_number), "uploadId": upload_id},
                    body=chunk,
                )
                if p_status != 200:
                    raise ExportError("EXPORT_IO_ERROR", f"Multipart upload part {part_number} failed (HTTP {p_status}).")
                etag = p_headers.get("etag")
                if not etag:
                    raise ExportError("EXPORT_IO_ERROR", f"Multipart part {part_number} missing ETag.")
                parts.append((part_number, etag))

            if total_read != size_bytes:
                raise ExportError("EXPORT_SIZE_MISMATCH", f"Source stream ended early for {key}.")
            if hasher.hexdigest() != expected_sha256:
                raise ExportError("EXPORT_DIGEST_MISMATCH", f"Source SHA-256 mismatch for {key}.")

            complete_xml = _build_complete_multipart_xml(parts)
            c_status, c_headers, c_body = self._request(
                "POST",
                key,
                query={"uploadId": upload_id},
                headers={"content-type": "application/xml"},
                body=complete_xml,
            )
            if c_status != 200:
                raise ExportError("EXPORT_IO_ERROR", f"CompleteMultipartUpload failed (HTTP {c_status}).")
            final_etag = _extract_xml_text(c_body, "ETag") or c_headers.get("etag")
            return PutResult(
                key=key,
                size_bytes=size_bytes,
                sha256=expected_sha256,
                etag=final_etag.strip('"') if final_etag else None,
                multipart=True,
            )
        except Exception:
            try:
                self._request("DELETE", key, query={"uploadId": upload_id})
            except Exception:
                pass
            raise

    def delete_object(self, key: str) -> None:
        clean = _validate_object_key(key)
        status, _, _ = self._request("DELETE", clean)
        if status not in (200, 204, 404):
            raise ExportError("EXPORT_IO_ERROR", f"Failed to delete object (HTTP {status}).")

    def probe(self, prefix: str = "", *, check_write: bool = False) -> ProbeResult:
        clean_prefix = prefix.strip("/")
        status, _, _ = self._request(
            "GET",
            "",
            query={"list-type": "2", "max-keys": "1", **({"prefix": clean_prefix + "/"} if clean_prefix else {})},
        )
        if status == 404:
            raise ExportError("EXPORT_BUCKET_NOT_FOUND", "Destination bucket does not exist.")
        if status != 200:
            raise ExportError("EXPORT_IO_ERROR", f"Destination list probe failed (HTTP {status}).")

        if check_write:
            probe_name = f"_envloop_probe_{uuid.uuid4().hex}.txt"
            probe_key = f"{clean_prefix}/{probe_name}" if clean_prefix else probe_name
            payload = b"envloop-export-probe\n"
            self.put_bytes(probe_key, payload, content_type="text/plain")
            try:
                stat = self.head_object(probe_key)
                if stat is None or stat.size_bytes != len(payload):
                    raise ExportError("EXPORT_IO_ERROR", "Write probe object verification failed.")
            finally:
                self.delete_object(probe_key)

        return ProbeResult(
            ok=True,
            provider=self._config.provider,
            bucket=self._config.bucket,
            prefix=clean_prefix,
            checked_write=check_write,
            detail="read_write_ok" if check_write else "read_ok",
        )


def _read_exact_up_to(stream: BinaryIO, limit: int) -> bytes:
    buf = bytearray()
    remaining = limit
    while remaining > 0:
        chunk = stream.read(min(_READ_CHUNK_BYTES, remaining))
        if not chunk:
            break
        buf.extend(chunk)
        remaining -= len(chunk)
    return bytes(buf)


def _extract_xml_text(xml_bytes: bytes, local_name: str) -> str | None:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == local_name and elem.text:
            return elem.text.strip()
    return None


def _build_complete_multipart_xml(parts: list[tuple[int, str]]) -> bytes:
    root = ET.Element("CompleteMultipartUpload")
    for number, etag in parts:
        part_el = ET.SubElement(root, "Part")
        ET.SubElement(part_el, "PartNumber").text = str(number)
        ET.SubElement(part_el, "ETag").text = etag
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
