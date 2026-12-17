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

"""Pure-CPU unit tests for ``ruainfer.core`` roles, manifest, and errors."""

from __future__ import annotations

import pytest

import ruainfer
from ruainfer.core import (
    BUILTIN_ROLES,
    MANIFEST_PATH,
    PROTOCOL_VERSION,
    RESERVED_ROLES,
    ManifestError,
    ModelRole,
    RoleEndpoint,
    RoleNotFoundError,
    RoleProtocol,
    StackManifest,
    default_protocol_for_role,
    normalize_role_name,
    parse_role,
    split_role_name,
)


def test_lazy_top_level_exports() -> None:
    assert ruainfer.__version__ == "0.1.0"
    assert ruainfer.ModelRole is ModelRole
    assert ruainfer.StackManifest is StackManifest
    assert ruainfer.RUAInferConfig.__name__ == "RUAInferConfig"
    assert ruainfer.DeploymentPlan.__name__ == "DeploymentPlan"
    with pytest.raises(AttributeError):
        _ = ruainfer.does_not_exist  # type: ignore[attr-defined]


def test_model_role_exact_six_members_and_variants() -> None:
    expected = {
        "planner",
        "observer",
        "decider",
        "duplex",
        "grounder",
        "segmenter",
        "am_actor",
        "custom",
    }
    assert {role.value for role in ModelRole} == expected
    assert len(ModelRole) == 8
    assert {r.value for r in BUILTIN_ROLES} == {
        "planner",
        "observer",
        "grounder",
        "segmenter",
    }
    assert {r.value for r in RESERVED_ROLES} == {"am_actor", "custom"}
    assert parse_role("PLANNER") is ModelRole.PLANNER
    assert parse_role("segmenter.sam3") is ModelRole.SEGMENTER
    assert split_role_name("grounder.molmo") == (ModelRole.GROUNDER, "molmo")
    assert normalize_role_name("SEGMENTER.SAM3") == "segmenter.sam3"
    assert default_protocol_for_role(ModelRole.PLANNER) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.OBSERVER) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.DECIDER) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.DUPLEX) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.GROUNDER) is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role("segmenter.sam3") is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role(ModelRole.AM_ACTOR) is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role(ModelRole.CUSTOM) is RoleProtocol.ROLE_RPC


def test_stack_manifest_roundtrip_and_variant_roles() -> None:
    manifest = StackManifest(
        stack="lento",
        hardware="v3",
        roles={
            "planner": RoleEndpoint(
                url="http://127.0.0.1:8000/v1",
                protocol="openai_http",
                model_id="Qwen/Qwen3.8-27B",
                capabilities=("chat", "prefix_caching"),
                endpoint_id="qwen27b",
                api="openai",
            ),
            "grounder": RoleEndpoint(
                url="http://127.0.0.1:8002",
                protocol="role_rpc",
                model_id="allenai/Molmo2-8B",
                capabilities=("point", "verify"),
                endpoint_id="molmo",
                api="grounder",
            ),
            "segmenter.sam3": RoleEndpoint(
                url="http://127.0.0.1:8003",
                protocol="role_rpc",
                model_id="facebook/sam3",
                capabilities=("segment", "point_prompt"),
                endpoint_id="sam3",
                api="segmenter",
            ),
        },
        extra={"mps": True},
    )
    assert manifest.protocol_version == PROTOCOL_VERSION == "1.0"
    assert MANIFEST_PATH == "/v1/ruainfer/manifest"

    raw_json = manifest.to_json()
    restored = StackManifest.from_json(raw_json)
    assert restored == manifest
    assert restored.require_role(ModelRole.GROUNDER).model_id == "allenai/Molmo2-8B"
    sam3_ep = restored.require_role("segmenter.sam3")
    assert sam3_ep.endpoint_id == "sam3"
    assert sam3_ep.api == "segmenter"
    with pytest.raises(RoleNotFoundError):
        restored.require_role(ModelRole.SEGMENTER)


def test_stack_manifest_validation_errors() -> None:
    with pytest.raises(ManifestError):
        RoleEndpoint(url="", protocol="role_rpc")
    with pytest.raises(ManifestError):
        RoleEndpoint(url="http://127.0.0.1:8000", protocol="grpc")
    with pytest.raises(ManifestError):
        StackManifest.from_dict(
            {
                "protocol_version": "1.0",
                "roles": {
                    "verifier": {
                        "url": "http://127.0.0.1:9000",
                        "protocol": "role_rpc",
                    }
                },
            }
        )


def test_omni_stream_protocol_round_trip() -> None:
    """RoleEndpoint and StackManifest preserve omni_stream protocol and ws_url."""
    from ruainfer.core import RoleProtocol

    manifest = StackManifest(
        stack="rua-omni",
        roles={
            "observer": RoleEndpoint(
                url="http://0.0.0.0:26794/v1",
                protocol=RoleProtocol.OMNI_STREAM.value,
                model_id="Qwen/Qwen2.5-Omni-7B",
                capabilities=("video_stream", "audio_stream"),
                api="omni_stream",
                ws_url="ws://0.0.0.0:26794/v1/video/chat/stream",
            )
        },
    )
    restored = StackManifest.from_json(manifest.to_json())
    obs = restored.require_role(ModelRole.OBSERVER)
    assert obs.protocol == "omni_stream"
    assert obs.ws_url == "ws://0.0.0.0:26794/v1/video/chat/stream"
