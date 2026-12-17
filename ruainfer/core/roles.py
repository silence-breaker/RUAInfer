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

"""Pure role taxonomy for RUAInfer Protocol v1 and v3 variant bindings."""

from __future__ import annotations

import re
from enum import Enum

_ROLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9][a-z0-9_-]*)?$")


class ModelRole(str, Enum):
    """Logical model roles served by a RUAInfer stack."""

    PLANNER = "planner"
    OBSERVER = "observer"
    DECIDER = "decider"
    DUPLEX = "duplex"
    GROUNDER = "grounder"
    SEGMENTER = "segmenter"
    AM_ACTOR = "am_actor"
    CUSTOM = "custom"


class RoleProtocol(str, Enum):
    """Transport protocol spoken by a role endpoint."""

    OPENAI_HTTP = "openai_http"
    OMNI_STREAM = "omni_stream"
    ROLE_RPC = "role_rpc"


BUILTIN_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.PLANNER,
        ModelRole.OBSERVER,
        ModelRole.GROUNDER,
        ModelRole.SEGMENTER,
    }
)

RESERVED_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.AM_ACTOR,
        ModelRole.CUSTOM,
    }
)

OPENAI_HTTP_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.PLANNER,
        ModelRole.OBSERVER,
        ModelRole.DECIDER,
        ModelRole.DUPLEX,
    }
)

ROLE_RPC_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.GROUNDER,
        ModelRole.SEGMENTER,
        ModelRole.AM_ACTOR,
        ModelRole.CUSTOM,
    }
)


def split_role_name(value: ModelRole | str) -> tuple[ModelRole, str | None]:
    """Split ``role`` or ``role.<variant>`` into base ``ModelRole`` and variant.

    Args:
        value: Role enum or string identifier (e.g. ``'segmenter.sam3'``).

    Returns:
        Tuple of ``(base_role, variant_or_none)``.

    Raises:
        ValueError: If ``value`` has invalid syntax or an unknown base role.
    """
    if isinstance(value, ModelRole):
        return value, None
    normalized = str(value).strip().lower()
    if not _ROLE_NAME_RE.match(normalized):
        raise ValueError(f"unknown model role: {value!r}")
    base, sep, variant = normalized.partition(".")
    try:
        parsed_base = ModelRole(base)
    except ValueError as exc:
        raise ValueError(f"unknown model role: {value!r}") from exc
    return parsed_base, (variant if sep else None)


def normalize_role_name(value: ModelRole | str) -> str:
    """Normalize and validate a role name, preserving any ``.<variant>`` suffix.

    Args:
        value: Role enum or string identifier.

    Returns:
        Lowercase normalized role key (e.g. ``'segmenter.sam3'``).

    """
    base, variant = split_role_name(value)
    return f"{base.value}.{variant}" if variant is not None else base.value


def parse_role(value: ModelRole | str) -> ModelRole:
    """Parse a string (including ``role.<variant>``) or ModelRole into base ModelRole.

    Args:
        value: Role enum or string identifier.

    Returns:
        Validated base ModelRole enum member.

    """
    base, _ = split_role_name(value)
    return base


def default_protocol_for_role(role: ModelRole | str) -> RoleProtocol:
    """Return the default wire protocol for a given role.

    Args:
        role: Logical role enum or string.

    Returns:
        RoleProtocol.OPENAI_HTTP for planner/observer, RoleProtocol.ROLE_RPC otherwise.
    """
    parsed = parse_role(role)
    if parsed in OPENAI_HTTP_ROLES:
        return RoleProtocol.OPENAI_HTTP
    return RoleProtocol.ROLE_RPC
