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

"""Service discovery manifest schema for RUAInfer stacks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ruainfer.core.errors import ManifestError, RoleNotFoundError
from ruainfer.core.roles import (
    ModelRole,
    RoleProtocol,
    normalize_role_name,
)

MANIFEST_PATH = "/v1/ruainfer/manifest"
PROTOCOL_VERSION = "1.0"


@dataclass(frozen=True)
class RoleEndpoint:
    """Resolved endpoint descriptor for a single logical model role."""

    url: str
    protocol: str
    model_id: str = ""
    capabilities: tuple[str, ...] = ()
    endpoint_id: str = ""
    api: str = ""
    ws_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not self.url.strip():
            raise ManifestError("RoleEndpoint 'url' must be a non-empty string")
        valid_protocols = {p.value for p in RoleProtocol}
        if self.protocol not in valid_protocols:
            raise ManifestError(
                f"invalid role protocol {self.protocol!r}; expected one of {sorted(valid_protocols)}"
            )
        if not isinstance(self.capabilities, tuple):
            object.__setattr__(
                self, "capabilities", tuple(str(c) for c in self.capabilities)
            )
        if not isinstance(self.extra, dict):
            object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the endpoint descriptor to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "url": self.url,
            "protocol": self.protocol,
            "model_id": self.model_id,
            "capabilities": list(self.capabilities),
        }
        if self.endpoint_id:
            payload["endpoint_id"] = self.endpoint_id
        if self.api:
            payload["api"] = self.api
        if self.ws_url:
            payload["ws_url"] = self.ws_url
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoleEndpoint:
        """Construct and validate a RoleEndpoint from a mapping.

        Args:
            data: Raw endpoint dictionary.

        Returns:
            Validated RoleEndpoint instance.

        Raises:
            ManifestError: If required fields are missing or malformed.
        """
        if not isinstance(data, Mapping):
            raise ManifestError("RoleEndpoint entry must be a mapping")
        url = data.get("url")
        protocol = data.get("protocol")
        if not isinstance(url, str) or not url:
            raise ManifestError("RoleEndpoint requires non-empty string 'url'")
        if not isinstance(protocol, str) or not protocol:
            raise ManifestError("RoleEndpoint requires non-empty string 'protocol'")
        capabilities_raw = data.get("capabilities", ())
        if not isinstance(capabilities_raw, (list, tuple)):
            raise ManifestError("RoleEndpoint 'capabilities' must be a list or tuple")
        extra_raw = data.get("extra", {})
        if not isinstance(extra_raw, Mapping):
            raise ManifestError("RoleEndpoint 'extra' must be a mapping")
        return cls(
            url=url,
            protocol=protocol,
            model_id=str(data.get("model_id", "")),
            capabilities=tuple(str(item) for item in capabilities_raw),
            endpoint_id=str(data.get("endpoint_id", "")),
            api=str(data.get("api", "")),
            ws_url=(
                str(data["ws_url"])
                if isinstance(data.get("ws_url"), str) and data.get("ws_url")
                else None
            ),
            extra=dict(extra_raw),
        )


@dataclass
class StackManifest:
    """Discovery manifest returned by ``GET /v1/ruainfer/manifest``."""

    protocol_version: str = PROTOCOL_VERSION
    stack: str = "default"
    hardware: str = "unknown"
    roles: dict[str, RoleEndpoint] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def get_role(self, role: ModelRole | str) -> RoleEndpoint | None:
        """Return the endpoint for a role (or ``role.<variant>``) if present."""
        key = role.value if isinstance(role, ModelRole) else str(role).strip().lower()
        return self.roles.get(key)

    def require_role(self, role: ModelRole | str) -> RoleEndpoint:
        """Return the endpoint for a role or raise RoleNotFoundError.

        Args:
            role: Role enum or string name (including ``role.<variant>``).

        Returns:
            Matching RoleEndpoint.

        Raises:
            RoleNotFoundError: If the role is absent from the manifest.
        """
        key = role.value if isinstance(role, ModelRole) else str(role).strip().lower()
        endpoint = self.roles.get(key)
        if endpoint is None:
            raise RoleNotFoundError(key, f"role {key!r} is missing from manifest")
        return endpoint

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "stack": self.stack,
            "hardware": self.hardware,
            "roles": {
                role: endpoint.to_dict() for role, endpoint in self.roles.items()
            },
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StackManifest:
        """Parse and validate a StackManifest from a dictionary.

        Args:
            data: Manifest payload dictionary.

        Returns:
            Parsed StackManifest instance.

        Raises:
            ManifestError: If the payload structure is invalid.
        """
        if not isinstance(data, Mapping):
            raise ManifestError("StackManifest payload must be a mapping")
        protocol_version = str(data.get("protocol_version", PROTOCOL_VERSION))
        stack = str(data.get("stack", "default"))
        hardware = str(data.get("hardware", "unknown"))
        roles_raw = data.get("roles", {})
        if not isinstance(roles_raw, Mapping):
            raise ManifestError("StackManifest 'roles' must be a mapping")
        roles: dict[str, RoleEndpoint] = {}
        for key, value in roles_raw.items():
            try:
                role_key = normalize_role_name(str(key))
            except ValueError as exc:
                raise ManifestError(f"unknown model role in manifest: {key!r}") from exc
            roles[role_key] = (
                value
                if isinstance(value, RoleEndpoint)
                else RoleEndpoint.from_dict(value)
            )
        extra_raw = data.get("extra", {})
        if not isinstance(extra_raw, Mapping):
            raise ManifestError("StackManifest 'extra' must be a mapping")
        return cls(
            protocol_version=protocol_version,
            stack=stack,
            hardware=hardware,
            roles=roles,
            extra=dict(extra_raw),
        )

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize the manifest to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, raw: str | bytes) -> StackManifest:
        """Deserialize a StackManifest from a JSON string or bytes.

        Args:
            raw: JSON text or UTF-8 bytes.

        Returns:
            Parsed StackManifest instance.

        Raises:
            ManifestError: If JSON decoding or validation fails.
        """
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid manifest JSON: {exc}") from exc
        return cls.from_dict(data)
