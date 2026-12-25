"""Extensible multi-cloud Provider registry for external Dataset export."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from .provider import (
    ExportCredentials,
    ExportDestinationConfig,
    ExportError,
    ExportProvider,
)
from .s3_compatible import S3CompatibleExportProvider

_REGION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    display_name: str
    default_addressing_style: str
    allowed_addressing_styles: tuple[str, ...]
    endpoint_template: str | None
    requires_explicit_endpoint: bool = False


ProviderFactory = Callable[[ExportDestinationConfig, ExportCredentials], ExportProvider]


def _normalize_s3_preset(spec: ProviderSpec, config: ExportDestinationConfig) -> ExportDestinationConfig:
    region = config.region.strip()
    if not region:
        raise ExportError("INVALID_EXPORT_DESTINATION", f"Region is required for provider '{spec.provider_id}'.")
    if not _REGION_RE.fullmatch(region):
        raise ExportError("INVALID_EXPORT_DESTINATION", f"Invalid region '{region}'.")

    endpoint = config.endpoint.strip()
    if not endpoint:
        if spec.requires_explicit_endpoint or not spec.endpoint_template:
            raise ExportError("INVALID_EXPORT_DESTINATION", f"Endpoint is required for provider '{spec.provider_id}'.")
        endpoint = spec.endpoint_template.format(region=region)

    style = (config.addressing_style or spec.default_addressing_style).strip().lower()
    if style not in spec.allowed_addressing_styles:
        raise ExportError(
            "INVALID_EXPORT_DESTINATION",
            f"Provider '{spec.provider_id}' requires addressing_style in {list(spec.allowed_addressing_styles)}.",
        )
    return replace(config, region=region, endpoint=endpoint, addressing_style=style)


def _make_s3_factory(spec: ProviderSpec) -> ProviderFactory:
    def _factory(config: ExportDestinationConfig, credentials: ExportCredentials) -> ExportProvider:
        normalized = _normalize_s3_preset(spec, config)
        return S3CompatibleExportProvider(normalized, credentials)

    return _factory


BUILTIN_PROVIDERS: dict[str, ProviderSpec] = {
    "volcengine_tos": ProviderSpec(
        provider_id="volcengine_tos",
        display_name="Volcengine TOS",
        default_addressing_style="virtual",
        allowed_addressing_styles=("virtual", "path"),
        endpoint_template="https://tos-s3-{region}.volces.com",
    ),
    "aliyun_oss": ProviderSpec(
        provider_id="aliyun_oss",
        display_name="Alibaba Cloud OSS",
        default_addressing_style="virtual",
        allowed_addressing_styles=("virtual",),
        endpoint_template="https://oss-{region}.aliyuncs.com",
    ),
    "tencent_cos": ProviderSpec(
        provider_id="tencent_cos",
        display_name="Tencent Cloud COS",
        default_addressing_style="virtual",
        allowed_addressing_styles=("virtual", "path"),
        endpoint_template="https://cos.{region}.myqcloud.com",
    ),
    "s3_compatible": ProviderSpec(
        provider_id="s3_compatible",
        display_name="S3 Compatible",
        default_addressing_style="path",
        allowed_addressing_styles=("virtual", "path"),
        endpoint_template=None,
        requires_explicit_endpoint=True,
    ),
}


class ExportProviderRegistry:
    """Registry mapping provider IDs to ExportProvider factories."""

    def __init__(self) -> None:
        self._specs: dict[str, ProviderSpec] = {}
        self._factories: dict[str, ProviderFactory] = {}

    def register(self, spec: ProviderSpec, factory: ProviderFactory) -> None:
        self._specs[spec.provider_id] = spec
        self._factories[spec.provider_id] = factory

    def list_specs(self) -> list[ProviderSpec]:
        return list(self._specs.values())

    def get_spec(self, provider_id: str) -> ProviderSpec | None:
        return self._specs.get(provider_id)

    def build(self, config: ExportDestinationConfig, credentials: ExportCredentials) -> ExportProvider:
        factory = self._factories.get(config.provider)
        if factory is None:
            raise ExportError("EXPORT_PROVIDER_UNSUPPORTED", f"Unsupported export provider '{config.provider}'.")
        return factory(config, credentials)


def default_registry() -> ExportProviderRegistry:
    registry = ExportProviderRegistry()
    for spec in BUILTIN_PROVIDERS.values():
        registry.register(spec, _make_s3_factory(spec))
    return registry


def build_export_provider(config: ExportDestinationConfig, credentials: ExportCredentials) -> ExportProvider:
    return default_registry().build(config, credentials)
