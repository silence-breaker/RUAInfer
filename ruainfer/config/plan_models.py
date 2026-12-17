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

"""Pure data models for ``DeploymentPlan`` and endpoint launch specifications."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PlanModel(BaseModel):
    """Base model for deterministic ``DeploymentPlan`` structures."""

    model_config = ConfigDict(extra="forbid")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan model to a plain JSON-compatible dictionary."""
        return self.model_dump(mode="json")

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the plan model to a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class PluginHookRecord(PlanModel):
    """Audit record describing what an opt-in plugin injected into an endpoint."""

    plugin: str
    env_keys: list[str] = Field(default_factory=list)
    cli_flags: list[str] = Field(default_factory=list)
    worker_extension_cls: str | None = None
    notes: list[str] = Field(default_factory=list)


class GatewayPlan(PlanModel):
    """Resolved gateway bind and control-plane endpoint URLs."""

    host: str
    port: int
    base_url: str
    cors_origins: list[str] = Field(default_factory=list)
    health_url: str
    manifest_url: str
    shutdown_url: str


class MpsPlan(PlanModel):
    """Resolved CUDA MPS configuration across endpoints using MPS."""

    enabled: bool
    pipe_directory: str
    log_directory: str
    endpoints: dict[str, int | None] = Field(default_factory=dict)


class EndpointLaunchSpec(PlanModel):
    """Deterministic launch specification for a single endpoint process group."""

    name: str
    model: str
    backend: Literal["vllm", "vllm_omni", "sglang", "role_worker"]
    api: str
    adapter: str | None = None
    runtime: str | None = None
    python: str
    host: str
    port: int
    unix_socket: str | None = None
    base_url: str
    healthcheck_url: str
    ws_url: str | None = None
    gpus: list[int] = Field(default_factory=list)
    tp: int = 1
    argv: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    applied_plugins: list[str] = Field(default_factory=list)
    plugin_hooks: list[PluginHookRecord] = Field(default_factory=list)
    log_file: str
    cmdline_markers: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_cli_option(self, flag: str) -> str | None:
        """Return the current value of ``flag`` in ``self.argv``, if present."""
        prefix = f"{flag}="
        for idx, token in enumerate(self.argv):
            if token == flag and idx + 1 < len(self.argv):
                return self.argv[idx + 1]
            if token.startswith(prefix):
                return token[len(prefix) :]
        return None

    def set_cli_option(
        self,
        flag: str,
        value: str | None = None,
        *,
        replace: bool = True,
    ) -> None:
        """Set or append a CLI option on ``self.argv`` without duplicating flags."""
        prefix = f"{flag}="
        if replace:
            cleaned: list[str] = []
            skip_next = False
            for idx, token in enumerate(self.argv):
                if skip_next:
                    skip_next = False
                    continue
                if token == flag:
                    if value is not None and idx + 1 < len(self.argv):
                        skip_next = True
                    elif (
                        value is None
                        and idx + 1 < len(self.argv)
                        and not self.argv[idx + 1].startswith("-")
                    ):
                        skip_next = True
                    continue
                if token.startswith(prefix):
                    continue
                cleaned.append(token)
            self.argv = cleaned

        self.argv.append(flag)
        if value is not None:
            self.argv.append(value)

    def merge_json_cli_option(
        self,
        flag: str,
        updates: dict[str, Any],
        *,
        prefer_updates: bool = True,
    ) -> dict[str, Any]:
        """Merge ``updates`` into a JSON-valued CLI option on ``self.argv``.

        Args:
            flag: CLI flag name (for example ``'--override-generation-config'``).
            updates: JSON dictionary fields to merge into the option.
            prefer_updates: When ``True``, ``updates`` overwrite existing keys.

        Returns:
            The merged dictionary written back to ``self.argv``.

        Raises:
            ValueError: If an existing option value is not a valid JSON object.
        """
        existing_raw = self.get_cli_option(flag)
        existing: dict[str, Any] = {}
        if existing_raw is not None:
            try:
                loaded = json.loads(existing_raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"existing {flag} value is not valid JSON: {existing_raw!r}"
                ) from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"existing {flag} value must decode to a JSON object")
            existing = loaded

        if prefer_updates:
            merged = {**existing, **updates}
        else:
            merged = {**updates, **existing}
        self.set_cli_option(flag, json.dumps(merged, sort_keys=True))
        return merged


class RoleManifestBinding(PlanModel):
    """Resolved manifest entry binding a logical role to an endpoint."""

    role: str
    endpoint: str
    api: str
    adapter: str | None = None
    base_url: str
    healthcheck_url: str
    ws_url: str | None = None
    model: str
    capabilities: list[str] = Field(default_factory=list)
    overrides: dict[str, Any] = Field(default_factory=dict)


class DeploymentPlan(PlanModel):
    """Pure, deterministic deployment plan produced from ``RUAInferConfig``."""

    stack_name: str
    log_dir: str
    gateway: GatewayPlan
    endpoints: dict[str, EndpointLaunchSpec] = Field(default_factory=dict)
    roles: dict[str, RoleManifestBinding] = Field(default_factory=dict)
    mps: MpsPlan | None = None
