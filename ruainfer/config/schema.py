# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict Pydantic v2 configuration schemas for RUAInfer v3."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ENDPOINT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
_ROLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9][a-z0-9_-]*)?$")
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", ""})


class StrictConfigModel(BaseModel):
    """Base Pydantic model enforcing ``extra='forbid'`` with zero legacy fallback."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
    )


class GatewayConfig(StrictConfigModel):
    """HTTP gateway registry and control-plane settings."""

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8080, ge=1, le=65535)
    cors: bool | list[str] = False
    cors_origins: list[str] = Field(default_factory=list)
    request_timeout_s: float = Field(default=30.0, gt=0.0)
    health_interval_s: float = Field(default=5.0, gt=0.0)
    shm_media_root: str = Field(default="/dev/shm/ruainfer/media", min_length=1)
    max_media_ring_items: int = Field(default=128, ge=8, le=4096)
    enable_control_shim: bool = False
    proxy_openai_roles: bool = False

    def resolved_cors_origins(self) -> list[str]:
        """Return the effective list of CORS allowed origins."""
        if self.cors_origins:
            return list(self.cors_origins)
        if self.cors is True:
            return ["*"]
        if isinstance(self.cors, list):
            return list(self.cors)
        return []


class MpsConfig(StrictConfigModel):
    """Per-endpoint NVIDIA CUDA MPS placement settings."""

    enabled: bool = True
    active_thread_percentage: int | None = Field(default=None, ge=1, le=100)
    pipe_directory: str = Field(default="/tmp/nvidia-mps", min_length=1)
    log_directory: str = Field(default="/tmp/nvidia-mps-log", min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _coerce_bool(cls, data: Any) -> Any:
        if isinstance(data, bool):
            return {"enabled": data}
        return data


class QuantizationConfig(StrictConfigModel):
    """Model weight and KV-cache quantization parameters."""

    method: str | None = None
    kv_cache_dtype: str = Field(default="auto", min_length=1)
    ssm_cache_dtype: str | None = None
    four_six_nvfp4: bool = False


class SpeculativeConfig(StrictConfigModel):
    """Speculative decoding settings for an endpoint."""

    enabled: bool = True
    method: Literal["dflash2", "dflash", "mtp", "point_ngram", "ngram", "suffix"]
    draft_model: str | None = None
    num_tokens: int = Field(default=7, ge=1)
    draft_sample_method: str | None = None
    draft_tp: int | None = Field(default=None, ge=1)
    prompt_lookup_min: int | None = Field(default=None, ge=1)
    prompt_lookup_max: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_lookup_bounds(self) -> SpeculativeConfig:
        if (
            self.prompt_lookup_min is not None
            and self.prompt_lookup_max is not None
            and self.prompt_lookup_min > self.prompt_lookup_max
        ):
            raise ValueError(
                f"prompt_lookup_min ({self.prompt_lookup_min}) must be <= "
                f"prompt_lookup_max ({self.prompt_lookup_max})"
            )
        return self


class PluginConfig(StrictConfigModel):
    """Opt-in plugin reference with optional configuration parameters."""

    name: str = Field(min_length=1)
    enabled: bool = True
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_str(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"name": data}
        return data


class EndpointConfig(StrictConfigModel):
    """Single deployment unit: 1 model, 1 backend, 1 process group."""

    model: str = Field(min_length=1)
    backend: Literal["vllm", "vllm_omni", "sglang", "role_worker"]
    api: (
        Literal["openai", "omni_stream", "grounder", "segmenter", "am_actor", "custom"]
        | None
    ) = None
    adapter: str | None = Field(default=None, min_length=1)
    runtime: Literal["vllm", "torch", "pytorch"] | None = None
    python: str | None = Field(default=None, min_length=1)
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int | None = Field(default=None, ge=1, le=65535)
    unix_socket: str | None = Field(default=None, min_length=1)
    gpus: list[int] = Field(default_factory=list)
    tp: int = Field(default=1, ge=1)
    dp: int = Field(default=1, ge=1)
    gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=1.0)
    max_model_len: int | None = Field(default=None, ge=1)
    max_num_seqs: int | None = Field(default=None, ge=1)
    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    dtype: str = Field(default="bfloat16", min_length=1)
    enable_prefix_caching: bool = True
    enable_cuda_graph: bool = True
    enforce_eager: bool = False
    mps: MpsConfig | None = None
    quantization: QuantizationConfig | None = None
    speculative: SpeculativeConfig | None = None
    capabilities: list[str] = Field(default_factory=list)
    plugins: list[PluginConfig] = Field(default_factory=list)
    args: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("gpus")
    @classmethod
    def _validate_gpus(cls, gpus: list[int]) -> list[int]:
        if any(g < 0 for g in gpus):
            raise ValueError(f"GPU indices must be non-negative, got {gpus}")
        if len(set(gpus)) != len(gpus):
            raise ValueError(f"duplicate GPU indices are not allowed: {gpus}")
        return gpus

    @model_validator(mode="after")
    def _validate_endpoint(self) -> EndpointConfig:
        if self.backend in ("vllm", "sglang", "vllm_omni"):
            allowed_apis = (
                ("omni_stream", "openai")
                if self.backend == "vllm_omni"
                else ("openai",)
            )
            default_api = "omni_stream" if self.backend == "vllm_omni" else "openai"
            if self.api is None:
                self.api = default_api  # type: ignore[assignment]
            elif self.api not in allowed_apis:
                raise ValueError(
                    f"backend {self.backend!r} only serves api={allowed_apis[0]!r}; "
                    if len(allowed_apis) == 1
                    else f"backend {self.backend!r} only serves api in {allowed_apis}; "
                    f"use backend='role_worker' for api={self.api!r}"
                )
            if self.adapter is not None:
                raise ValueError(
                    f"adapter={self.adapter!r} is only valid with backend='role_worker'"
                )
            if self.runtime is not None:
                raise ValueError(
                    f"runtime={self.runtime!r} is only valid with backend='role_worker'"
                )
        else:
            if self.api is None or self.api == "openai":
                raise ValueError(
                    "backend='role_worker' requires api in "
                    "('grounder', 'segmenter', 'am_actor', 'custom')"
                )
            if not self.adapter:
                raise ValueError("backend='role_worker' requires a non-empty 'adapter'")
            if self.runtime is None:
                self.runtime = "vllm"

        if self.gpus and self.tp > len(self.gpus):
            raise ValueError(
                f"tensor parallelism tp={self.tp} exceeds assigned gpus={self.gpus}"
            )

        if (
            "shared_endpoint_with" in self.args
            or "shared_endpoint_with" in self.options
        ):
            raise ValueError(
                "shared_endpoint_with is removed in v3; bind multiple roles "
                "to the same endpoint name in 'roles' instead"
            )

        seen_plugins: set[str] = set()
        for plugin in self.plugins:
            if plugin.name in seen_plugins:
                raise ValueError(
                    f"duplicate plugin {plugin.name!r} configured on endpoint"
                )
            seen_plugins.add(plugin.name)
        return self


class RoleBinding(StrictConfigModel):
    """Binding from a logical role (or ``role.<variant>``) to an endpoint."""

    endpoint: str = Field(min_length=1)
    capabilities: list[str] | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    overrides: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_str(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"endpoint": data}
        return data


def _hosts_conflict(host_a: str, host_b: str) -> bool:
    a = host_a.strip().lower()
    b = host_b.strip().lower()
    return a == b or a in _WILDCARD_HOSTS or b in _WILDCARD_HOSTS


def validate_port_assignments(
    config: RUAInferConfig,
    *,
    gateway_host: str | None = None,
    gateway_port: int | None = None,
) -> None:
    """Validate that gateway and endpoints have no port or Unix socket collisions.

    Args:
        config: Validated RUAInfer configuration.
        gateway_host: Optional override for gateway bind host.
        gateway_port: Optional override for gateway bind port.

    Raises:
        ValueError: If any port or Unix socket path collides.
    """
    gw_host = gateway_host if gateway_host is not None else config.gateway.host
    gw_port = gateway_port if gateway_port is not None else config.gateway.port

    bound_ports: list[tuple[str, str, int]] = [("gateway", gw_host, gw_port)]
    seen_sockets: dict[str, str] = {}

    for name, ep in config.endpoints.items():
        if ep.port is not None:
            for owner, owner_host, owner_port in bound_ports:
                if owner_port == ep.port and _hosts_conflict(owner_host, ep.host):
                    raise ValueError(
                        f"port collision on {ep.port}: endpoint {name!r} "
                        f"({ep.host}:{ep.port}) conflicts with {owner} "
                        f"({owner_host}:{owner_port})"
                    )
            bound_ports.append((f"endpoint {name!r}", ep.host, ep.port))
        if ep.unix_socket is not None:
            prev = seen_sockets.get(ep.unix_socket)
            if prev is not None:
                raise ValueError(
                    f"unix_socket collision on {ep.unix_socket!r}: endpoints "
                    f"{prev!r} and {name!r}"
                )
            seen_sockets[ep.unix_socket] = name


class RUAInferConfig(StrictConfigModel):
    """Top-level 4-concept RUAInfer v3 deployment configuration."""

    name: str = Field(default="default", min_length=1)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    plugins: list[PluginConfig] = Field(default_factory=list)
    endpoints: dict[str, EndpointConfig] = Field(min_length=1)
    roles: dict[str, RoleBinding] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_stack(self) -> RUAInferConfig:
        for ep_name in self.endpoints:
            if not _ENDPOINT_NAME_RE.match(ep_name):
                raise ValueError(f"invalid endpoint name: {ep_name!r}")

        seen_plugins: set[str] = set()
        for plugin in self.plugins:
            if plugin.name in seen_plugins:
                raise ValueError(
                    f"duplicate top-level plugin {plugin.name!r} configured"
                )
            seen_plugins.add(plugin.name)

        for role_name, binding in self.roles.items():
            if not _ROLE_NAME_RE.match(role_name):
                raise ValueError(
                    f"invalid role name {role_name!r}; expected 'role' or "
                    "'role.<variant>' using lowercase letters, digits, underscores"
                )
            if binding.endpoint not in self.endpoints:
                available = ", ".join(sorted(self.endpoints))
                raise ValueError(
                    f"role {role_name!r} binds to unknown endpoint "
                    f"{binding.endpoint!r}; available endpoints: [{available}]"
                )

        validate_port_assignments(self)

        # Validate MPS directory consistency per GPU when multiple endpoints enable MPS.
        gpu_mps_dirs: dict[int, tuple[str, str, str]] = {}
        for ep_name, ep in self.endpoints.items():
            if ep.mps is None or not ep.mps.enabled:
                continue
            for gpu_id in ep.gpus:
                prev = gpu_mps_dirs.get(gpu_id)
                cur = (ep.mps.pipe_directory, ep.mps.log_directory, ep_name)
                if prev is not None and (prev[0], prev[1]) != (cur[0], cur[1]):
                    raise ValueError(
                        f"conflicting CUDA MPS directories on GPU {gpu_id} "
                        f"between endpoints {prev[2]!r} and {ep_name!r}"
                    )
                gpu_mps_dirs[gpu_id] = cur

        return self
